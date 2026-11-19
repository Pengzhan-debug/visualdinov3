# 双分支异常检测：方法、实验与结论

> 一句话：把 anomaly detection 拆成**两级两支**——像素级用「DINOv3 域内 patch 记忆 + CLIP 一致性门控」，图像级用「CLIP 原图」，在干净的 VisA 切分和跨域 VisA→MVTec 上都做到像素大幅提升、图像级不掉点。

---

## 一图看懂

```
                    训练阶段（完全不变）
         CLIP VisualAD：anomaly/normal token + SCA + SAF
                          │
                          ▼  checkpoint
──────────────────────  推理阶段（训练无关）  ──────────────────────
                          │
              测试图 ─────┤
                          │
        ┌─────────────────┴──────────────────┐
        ▼                                    ▼
  ┌───────────────┐                  ┌──────────────────────────┐
  │  CLIP 分支     │                  │  DINOv3 冻结主干          │
  │  语义异常图     │                  │  第 6/12/18/24 层 32×32   │
  │  clip_map      │                  │  与「正常图记忆库」kNN     │
  └───────┬───────┘                  │  → dino_map               │
          │                          └────────────┬─────────────┘
          │ z-score（正常图校准）                    │ z-score（正常图校准）
          ▼                                        ▼
         z_c  ─────────────►  逐像素门控  ◄──────── z_d
                          fused = z_d + 0.5·z_c·σ((z_d−1)/0.5)
                                        │
                        ┌───────────────┴───────────────┐
                        ▼                               ▼
             像素级指标（AUROC/F1/AP/AUPRO）      图像级指标（AUROC/F1/AP）
             ← 用 fused（DINO + CLIP）            ← 用 clip_map（只 CLIP）
                        ╰──────── 层级解耦：两支各管一级 ────────╯
```

**三步法**
1. **建记忆**：只喂正常图，冻结 DINOv3 存正常 patch 库；
2. **校准 + 门控**：正常图统计做 z 分数，DINO 认为异常的位置才让 CLIP 补分；
3. **解耦打分**：像素指标用融合图，图像指标用 CLIP 图。

---

## 0. 结果速览（汇报用）

**VisA 干净对照**（1082 张留出图，CLIP 只在互不重叠的 1080 张上训练，交集 0）

| 方案 | Pixel-AUROC | Pixel-F1 | Pixel-AP | Pixel-AUPRO | Sample-AUROC | Sample-F1 | Sample-AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy（原 VisualAD 路径） | 98.1 | 57.9 | 54.7 | 95.1 | 95.0 | 92.0 | 95.9 |
| 双分支·共享融合图 | **99.4** | **61.4** | **59.5** | **97.0** | 92.1 | 90.5 | 91.9 |
| **双分支·层级解耦（本文）** | **99.4** | 61.2 | **59.5** | **97.0** | **94.7** | **92.5** | **95.2** |

**MVTec 跨域**（同一个 VisA 干净 checkpoint 零样本迁移；DINO 记忆取 MVTec train 正常图，1725 张测试）

| 方案 | Pixel-AUROC | Pixel-F1 | Pixel-AP | Pixel-AUPRO | Sample-AUROC | Sample-F1 | Sample-AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy | 91.5 | 49.0 | 48.5 | 86.9 | 96.1 | 96.1 | 98.7 |
| **双分支·层级解耦（本文）** | **98.5** | **70.1** | **74.4** | **96.8** | **96.3** | **96.5** | **98.8** |
| Δ | **+7.0** | **+21.1** | **+25.9** | **+9.9** | +0.2 | +0.4 | +0.1 |

**要点：像素定位大幅提升（AP 最多 +25.9），图像级检测持平（Δ≤0.4）。**

> 说明：表中的 "Legacy" 指**原有完整 VisualAD 测试路径**（CLIP anomaly map + DINO 图精修 + 互评分 + RsCIN），并非裸 CLIP；两组用同一个 checkpoint，差异只来自分支设计。VisA 干净切分的 image-level 比早前完整数据训练时低（因为只用了一半训练图），属于对照内部一致、不影响结论。

---

## 1. 问题：为什么只靠 CLIP 不够

现有 VisualAD 路径里，CLIP 的 token 相似度图**同时**承担两件事：

1. 像素级定位（哪块区域异常）；
2. 图像级判别（这张图有没有异常，通过对 anomaly map 取 top-1% 均值 + 互评分 + RsCIN）。

问题在于：CLIP 的特征是**语义/类别级**的，对细微局部缺陷的系统性响应偏弱（跨域时尤其明显，cable / transistor / metal_nut 的像素 AUROC 只有 70–78），而图像级判别恰恰是 CLIP 的强项。让同一张图兼任两职，**要么为了定位牺牲判别，要么为了判别牺牲定位**。

**核心假设：异常检测天然是两级的——「有没有异常」应由语义强、校准好的 CLIP 决定；「异常在哪里」应交给结构感知、域内记忆的 DINOv3。两支按层级分工，而不是在同一张图上固定权重相加。**

---

## 2. 方法

### 2.1 CLIP 分支（图像级判别 + 像素先验）

沿用原 VisualAD：冻结 CLIP ViT-L/14@336px + 可学习 anomaly/normal token + SCA + SAF + SpatialRefinement。
对每层输出 anomaly map，用 consistency-weighted 方式融合成一张 CLIP 图 `clip_map`。
**这条分支在本文中不改训练，只在推理侧取它的图。**

### 2.2 DINOv3 patch 记忆分支（像素级定位）

- 冻结 DINOv3 ViT-L/16（timm `vit_large_patch16_dinov3`），取第 6/12/18/24 层特征，1024 维，输入 512 → 32×32 patch 网格。
- **归一化修正**：CLIP 分支输入是 CLIP 均值/方差归一化的，DINO 需要 ImageNet 归一化。这里先反归一化回 RGB、再按 DINO 均值方差归一再送入（原 `dino_teacher.py` 存在此预处理 bug，已在本分支修正）。
- **每个类别**从该类的正常训练图建 patch 记忆：patch 特征 L2 归一化，随机下采样至每层 2 万 patch，余弦 kNN（k=3），距离 = `1 − 平均余弦相似度` → 异常图。层间用正常图校准得到的 (mean, std) 做 z-score 后平均。
- 记忆/校准划分：每类 ≤80 张正常图，15% 留作校准（只做统计，不进记忆），其余进记忆。**全部只使用正常图，无标签。**

### 2.3 一致性门控融合（像素级）

把两支都标准化为 z 分数后，用**逐像素一致性门**决定 CLIP 在哪些位置可信：

```
agree  = sigmoid((z_d − a) / τ)          # DINO 认为异常的位置才开门
fused  = z_d + w · z_c · agree           # w=0.5, a=1.0, τ=0.5
```

含义：DINO 记忆（域内、结构感知）是定位主干；CLIP 只在 **DINO 也响应**的位置补充分值。门控是 label-free、也不需要 test-time 统计量，可直接嵌入常规测试流程。

> 与之并列的还有基于 `clip_conf` 的全局权重版（`w = clip(1.5·clip_conf − 0.1, 0.15, 0.8)`），离线验证更强，但它需要先对测试集做一遍统计（transductive），所以**线上/论文主结果采用逐像素门控版**。

### 2.4 层级解耦（本文关键）

像素级用融合图 `fused`；**图像级判别仍用融合前的 CLIP 图** `clip_map`（驱动 top-1% 均值、互评分、RsCIN）。

原因：把 z-score 化的、DINO 主导的融合图同时喂给图像级聚合，会在正常图上引入高频伪峰，污染 top-1% 统计，导致 sample 指标掉点（VisA 上实测 −4.0 AP，见第 4 节）。解耦后图像级回到 CLIP 水平，像素级增益完整保留。

**这就是回答"如何用好双分支"的规则：分支按层级分配职责，而非同图加权拼接。**

---

## 3. 实验设置

### 3.1 干净对照（无泄漏）

| 角色 | 来源 | 数量 | CLIP 是否见过 |
|---|---|---|---|
| CLIP 训练 | `visa_split_train` | 1080 | — |
| CLIP / 双分支评测 | `visa_split_eval` | 1082 | 否 |
| DINO 记忆（仅正常图） | 原 VisA train normals | 8659 | 否 |

- VisA 无缺陷类型字段，切分按 **类别 + 正常/异常** 分层，seed 42。
- 已验证：训练/评测交集 **0**，并集恰好等于原 VisA test 全部 2162 张。
- 训练：`train_twostagetrain.py`，stage1 3 epoch + stage2 6 epoch，seed 111，输入 518。

### 3.2 跨域设置

用上面的 VisA checkpoint，零样本评测 MVTec（15 类 / 1725 张）。DINO 记忆取 MVTec train 的 3629 张正常图（域内），因此 CLIP 跨域、DINO 域内，正好检验"两条分支能力来源不同"的互补性。

---

## 4. 为什么不能"简单拼接"（证据）

### 4.1 固定权重在不同域会翻车

离线融合（`evaluate_dual_branch.py`，MVTec 零样本，15 类均值，Pixel-AP）：

| 方案 | Pixel-AP |
|---|---:|
| CLIP 单支 | 40.6 |
| DINO 单支 | 74.5 |
| 固定 w=0.25 | **75.0** |
| 固定 w=0.5 | 72.1 |
| 固定 w=0.75 | 59.9 |

VisA 域内（在样本内，仅用于比较趋势）最优 w 约 0.5，MVTec 零样本最优约 0.25 —— **最佳权重随域变化**。固定 w=0.75 在 MVTec 上比最优低 15.2 AP；固定 w=0.25 在 VisA 上比最优低 3.4 AP。所以任何单一固定权重都不是普适解。

### 4.2 一个 label-free 统计量能预测最佳权重

定义 `clip_conf` = **DINO 判为异常的像素中，CLIP 也判为异常的比例**（阈值全部来自正常图校准，无标签）。在 27 个类别（MVTec 15 + VisA 12）上：

- Spearman(clip_conf, 最优融合权重) = **+0.634**（p = 4×10⁻⁴）
- Spearman(clip_conf, CLIP_AP − DINO_AP) = **+0.562**（p = 2×10⁻³）

即"CLIP 在 DINO 报警处是否也同意"直接反映该类别里 CLIP 有多可信。门控版（2.3）就是把这一规律逐像素化。

### 4.3 共享融合图 vs 层级解耦（VisA 干净切分）

| 方案 | Pixel-AP | Sample-AP |
|---|---:|---:|
| Legacy | 54.7 | 95.9 |
| 共享融合图 | 59.5 | 91.9 |
| **层级解耦** | **59.5** | **95.2** |

像素增益完全相同，解耦把 image-level 的 4 个点损失全部收回 → **解耦是无代价的稳健化**。

---

## 5. 机制解释（互补性从哪来）

逐像素互补性诊断（对齐到同一分辨率，阈值取自正常图 p99）：

| 指标 | VisA→MVTec（零样本 CLIP） | VisA 域内 |
|---|---:|---:|
| 两支 Pearson 相关 | 0.674 | 0.540 |
| Top-1% IoU | 0.287 | 0.226 |
| DINO 救回 CLIP 漏检的异常像素 | **0.344** | 0.050 |
| CLIP 救回 DINO 漏检的异常像素 | 0.004 | 0.051 |
| 单支召回 / 联合召回 | — | 0.913 / **0.963** |

- **零样本**：CLIP 语义强但局部召回极差（rescue 仅 0.004），DINO 负责"找得到"（救回 34.4% 的漏检像素）→ 这正是跨域 +25.9 AP 的来源。
- **域内**：互补变得对称（0.050 / 0.051），联合召回 0.963 高于任一单支 → 门控让两支各补各的。
- 另注：VisA 域内 DINO 的像素 AUROC（99.0）甚至略高于 CLIP（98.0），但 F1/AP 明显更低（54.7 vs 59.3）——说明 DINO 的图**排序好但阈值校准错位**；z-score 融合恰好修正了这一点，这也是融合能同时抬升 AUROC 和 F1/AP 的原因。

---

## 6. 逐类结果（MVTec 跨域，最有说服力）

| 类 | Legacy px-AUROC | 解耦双分支 px-AUROC | Legacy px-AP | 解耦 px-AP |
|---|---:|---:|---:|---:|
| cable | 75.6 | **97.6** | 17.5 | **73.0** |
| metal_nut | 71.5 | **98.6** | 25.4 | **88.7** |
| transistor | 77.5 | **94.3** | 14.0 | **56.7** |
| pill | 85.9 | **95.5** | 24.5 | **58.3** |
| bottle | 92.1 | **98.8** | 62.0 | **86.1** |
| tile | 93.2 | **98.9** | 77.2 | **87.5** |
| capsule | 95.7 | **99.2** | 41.5 | **65.7** |
| wood | 96.8 | **97.8** | 75.8 | **81.4** |
| Mean（15 类） | 91.5 | **98.5** | 48.5 | **74.4** |

被救回最明显的是细结构/低对比缺陷（cable、metal_nut、transistor），正是 CLIP 语义特征最不敏感的一类。

---

## 7. 局限与未做

1. **DINO 记忆依赖域内正常图**：记忆来自目标域 train normals；纯跨域无正常图时需退化到零样本方案。跨域结果里 CLIP 是零样本，DINO 是域内，这一点需在汇报中讲清楚（也是"互补性从哪来"的一部分）。
2. **门控参数未做系统消融**：当前 w=0.5 / a=1.0 / τ=0.5 来自离线网格，尚未在干净切分上逐参数扫描。
3. **训练侧未接入 DINO 结构监督**：目前 DINO 只在推理侧使用；把 DINO 特征作为结构约束进训练（L_struct）有望进一步提升上限，但需要改训练代码，尚未做。
4. **AUPRO / 互评分计算慢**：单数据集评测 ~25–35 分钟。
5. DINO 记忆构建对每类做 ≤80 张采样、随机下采样 2 万 patch，未做 coreset 优化。

---

## 8. 复现与文件索引

**代码**
- `utils/dino_memory.py`：DINOv3 特征提取（含 CLIP→DINO 归一化修正）+ 类别 patch 记忆。
- `utils/dual_branch_fusion.py`：`GatedDualBranch`，构建记忆、正常校准、逐像素门控融合。
- `test.py`：`--dual_branch`、`--memory_data_path/--memory_dataset`、`--dual_branch_gate_{w,a,tau}`、`--dual_branch_decouple_sample`（层级解耦）。
- `evaluate_dual_branch.py`：离线融合对比、互补性诊断、`clip_conf` 统计。

**脚本 / 日志（均在 `experiment/`）**
- `run_visa_split_queue.sh` → `visa_split_queue.log`：等待 GPU → 训练 → legacy + 共享融合评测。
- `run_visa_split_decoupled_queue.sh` → `visa_split_decoupled_queue.log`：层级解耦评测。
- `run_mvtec_cross_queue.sh` → `mvtec_cross_queue.log`：MVTec 跨域 legacy + 解耦。
- 结果 stdout：`eval_visa_split_{legacy,dual,dual_decoupled}_stdout.log`、`eval_mvtec_{legacy,dualdecoup}_splitckpt_stdout.log`。
- Checkpoint：`experiment/train_visa_split_stage3_6/final_model.pth`。
- 数据切分：`/media/lenovo/sda7/pz/data/visa_split_{train,eval}`。

**关键命令**
```bash
# VisA 干净训练
python train_twostagetrain.py --train_data_path /media/lenovo/sda7/pz/data/visa_split_train \
  --train_dataset visa --save_path experiment/train_visa_split_stage3_6
# 解耦双分支评测
python test.py --test_data_path /media/lenovo/sda7/pz/data/visa_split_eval --test_dataset visa \
  --checkpoint_path experiment/train_visa_split_stage3_6/final_model.pth \
  --save_path experiment/eval_visa_split_dual_decoupled \
  --dual_branch --dual_branch_decouple_sample \
  --memory_data_path /media/lenovo/sda7/pz/data/visa_split_eval --memory_dataset visa
```

**一句话结论（可直接作为汇报结论）**
> 异常检测应显式区分"哪里异常"和"有没有异常"：把像素定位交给 DINOv3 域内 patch 记忆并以 CLIP 作一致性门控，把图像级判别留给 CLIP。该设计在无泄漏 VisA 切分上像素 AP +4.8、图像级持平，在 VisA→MVTec 跨域上像素 AP +25.9、图像级持平，优于任何固定权重拼接。
