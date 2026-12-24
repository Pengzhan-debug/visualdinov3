# 无参考样本的跨域零样本异常检测方法（Bank-Free Zero-Shot AD）

## 当前主模型为 V2-F 双校准（v2_dual）

复用第 32 节 V2 联合训练的最终权重。VisualAD 提供基础异常图，DINOv3 第 12、18 层共享投影用于局部证据和结构定位，第 24 层用于 4×4 区域关系建模和局部图传播。推理保留区域关系头，关闭 G 注入，不使用 V3 适配器和 V4 分流。图像评分使用第 2 轮源域正常图统计量，像素定位使用第 6 轮统计量。只有测试 VisA 时使用 MVTec 训练，其他目标统一使用 VisA 训练。每张目标图独立推理。

```bash
# 默认评估 13 个目标
bash experiment/run_zs_joint_stage3_v2.sh
# 单独评估 MVTec
TARGET_DATASET=mvtec bash experiment/run_zs_joint_stage3.sh
```

需要 GPU 机器上保留的 V2 权重和第 33 节的对照记录。已通过校验的结果会直接复用。如需重新推理，可给批量命令设置新的 `STUDY_ROOT`，用 `V2_ROOT` 和 `WARMUP_ROOT` 指定非默认的源归档。默认汇总见 [V2-F 结果](experiment/zs_joint_stage3_v2_dual/summary.json)。图像和像素 AUROC 分别为 91.061% 和 93.059%。以下各节保留历史实验，V3 和 V4 仅作对照。

---

## 0. TL;DR

| 项目 | 结论 |
|---|---|
| 设定 | 单图独立推理；无 memory bank、无测试流 bank、无 MuSc/RsCIN、无跨图聚合 |
| 冻结骨干 | CLIP ViT-L/14-336（VisualAD 轻头）+ DINOv3 ViT-L/16，全程冻结 |
| 可训练 | Stage-2 局部校正头（≈0.5M）、Stage-3 边门 MLP（≈9K） |
| 最强稳健项 | **A1：零训练的固定图传播**（DINO 邻域软传播 Z0），像素 AP +5.2、AUROC +1.4、F1 +3.5，图像级零损失 |
| 学习模块现状 | A2≈A1（门塌缩为近恒等传播）；B0/B1/B2 在 pilot 规模下中性 |
| 跨域表现（MVTec 15 类均值） | A0 89.8/44.0/41.5/85.0 → A1 **91.2/47.5/46.7/86.5** |

（像素 AUROC / F1 / AP / AUPRO，AUPRO 在固定 FPR 区间 [0, 0.30] 上积分）

---

## 1. 设定与定位

### 1.1 问题定义

给定源域 $S$（VisA，带缺陷掩码）与目标域 $T$（MVTec，**只有测试图，不提供任何正常样本**），
在 $S$ 上训练一次，之后对 $T$ 的每张图独立输出：

- 像素级异常图 $M\in[0,1]^{H\times W}$
- 图像级异常分数 $s\in\mathbb{R}$

约束：

1. **无参考库**：不存目标域 patch、不建 memory、不在测试流上做 kNN/互评分。
2. **单图独立**：$s(x)$ 与 $M(x)$ 只依赖 $x$ 本身，与同批其他图无关（已验证打乱评测顺序后结果比特级一致）。
3. **跨域**：源域训练一次，直接迁移到目标域，不做目标域微调。

### 1.2 与旧两条路线的区别

| 路线 | 是否用目标域正常样本 | 是否跨图 | 代表实现 |
|---|---|---|---|
| memory（dual-branch） | 是，建 DINO patch 库 | 否（库固定） | `utils/dino_memory.py` |
| zeromode / test-stream bank | 否，但用**测试流**其他图 | 是（留一图 kNN） | `utils/test_stream_bank.py`、MuSc |
| **本方法（bank-free）** | **否** | **否** | `zero_shot/` |

本方法是三条路线里唯一同时满足"无参考样本 + 单图独立"的，代价是失去库带来的强判别力（见 §7、§8）。

---

## 2. 总体框架

### 2.1 流程图（ASCII）

```
      源域 VisA（含缺陷掩码）                          目标域（MVTec，仅测试图）
 ┌────────────────────────────────┐            ┌────────────────────────────────────┐
 │ 训练期（CLIP / DINOv3 全程冻结） │            │ 推理期（单图，无库、无跨图聚合）      │
 │                                │            │                                    │
 │  图 → CLIP ViT-L/14（冻结）     │            │  图 → CLIP（同一套冻结权重）         │
 │      + SCA + SAF + Refine(冻结) │            │      → 逐层异常图 → Z0  ──┬──► 图像级分│
 │      → 逐层异常图 Z0            │            │                         │     =top1%(Z0)│
 │                                │            │                         │     六组相同  │
 │  ── Stage-2 ──                 │            │                         ▼              │
 │  [CLIP 网格 ⊕ DINO 投影]        │  权重       │                   Z1 = Z0 + Δ（b 组） │
 │      → 1×1→3×3→1×1 → Δ          │ ─────────► │                         │              │
 │      → Z1 = Z0 + Δ              │            │                         ▼              │
 │                                │            │  图 → DINOv3（冻结）→ 32×32 patch      │
 │  图 → DINOv3 ViT-L/16（冻结）   │            │       → 5×5 窗口 top-8 固定邻接图 a_ij │
 │      → patch 特征               │            │                         │              │
 │      → 固定邻接图 a_ij           │            │                         ▼              │
 │                                │            │  ── Stage-3 ──                         │
 │  ── Stage-3 ──                 │  权重       │  边描述子 → 门 MLP → g_ij ∈ [0,1]      │
 │  [多层相似度 ⊕ 距离 ⊕ |Δz|]      │ ─────────► │  传播 Z' = Z + α Σ_j a_ij g_ij (Z_j−Z_i)│
 │      → 边门 MLP → g_ij          │            │  α = 0.3                               │
 └────────────────────────────────┘            └────────────────────────────────────┘
```

### 2.2 流程图（mermaid）

```mermaid
flowchart TB
    subgraph SRC["源域训练（冻结 CLIP + DINOv3）"]
        I1["源域图像"] --> C1["CLIP ViT-L/14\nSCA+SAF+Refine（冻结）"]
        C1 --> Z0["逐层异常图 Z0"]
        I1 --> D1["DINOv3 ViT-L/16（冻结）"]
        D1 --> G1["固定邻接图 a_ij\n5×5 窗口 top-8"]
        Z0 --> H2["Stage-2 校正头 Δ（训练）"]
        D1 --> H2
        H2 --> Z1["Z1 = Z0 + Δ"]
        Z0 --> H3["Stage-3 边门 MLP（训练）"]
        Z1 --> H3
        D1 --> H3
        G1 --> H3
        H3 --> L1["传播后像素图\n+ 边标签 BCE"]
        MASK["源域缺陷掩码"] --> L1
        MASK --> H2
    end
    subgraph TGT["目标域推理（单图独立）"]
        I2["目标图像"] --> C2["CLIP（冻结）"] --> Z0T["Z0"]
        Z0T --> S["图像级分 = top1%(Z0)"]
        Z0T --> P1["A0 / A1 / A2"]
        Z0T --> Z1T["Z1 = Z0 + Δ"] --> P2["B0 / B1 / B2"]
        I2 --> D2["DINOv3（冻结）"] --> GR["固定图 a_ij"]
        Z0T --> GATE["Stage-3 门 g_ij"]
        Z1T --> GATE
        GR --> GATE
        GATE --> PROP["像素图 Z'"]
        GR --> PROP
    end
    H2 -. "head_best.pth" .-> Z1T
    H3 -. "gate_best.pth" .-> GATE
```

---

## 3. 三个训练阶段

| 阶段 | 训练模块 | 冻结 | 损失 | 选模 | 产物 |
|---|---|---|---|---|---|
| **Stage-1** | VisualAD CLIP 轻头（anomaly/normal token + SCA + SAF + SpatialRefinement） | DINOv3 | VisualAD 原损失 | 分割/分类 | 生成 Z0 的 CLIP 权重 |
| **Stage-2** | `LocalCorrectionHead`（校正头 Δ） | CLIP、DINOv3 | 加权 focal + dice（难像素 ×3） | 源域 val 像素 AP | `head_best.pth` |
| **Stage-3** | `EdgeGateMLP`（边门 g_ij） | CLIP、DINOv3、图 a_ij | 传播图 focal+dice + 0.2×类平衡边 BCE | 源域 val 像素 AP | `gate_best.pth` |

### 3.1 Stage-1：CLIP 异常图生成器（Z0）

沿用 VisualAD：冻结 CLIP ViT-L/14-336，在源域训练 learnable anomaly/normal token、SCA（空间感知交叉注意力）、SAF（共享瓶颈适配器）、`ln_post` 与 10 参数的 `SpatialRefinement`。

逐层异常图为 `1 − cosine(patch, 正常原型)`，按层求和（`z0_mode=sum`，或可选 `consistency` 融合）：

$$Z_0=\sum_{\ell\in\mathcal{L}}\Big(1-\cos\big(f_\ell(x),\,p_\ell\big)\Big)$$

图像级分数固定为 $s=\mathrm{top1\%}(Z_0)$ 的均值——六组实验都锁死它，保证差异只来自像素图。

> 本实验直接使用已在 VisA 干净划分上训练好的权重 `experiment/train_visa_split_stage3_6/final_model.pth`（CLIP 分支零样本到目标域）。

### 3.2 Stage-2：DINOv3 局部校正头

输入：CLIP 的 SAF 网格特征（1024 维/层）与 DINOv3 patch 特征（1024 维，经可学习线性投影到 128）。二者对齐到 CLIP 网格后拼接，经 `1×1 → 3×3 → 1×1` 卷积输出**有符号**残差 $\Delta$。

$$Z_1 = Z_0 + \Delta,\qquad \Delta=\mathrm{Conv}_{3\times3}\big([\,g^{clip}_\ell;\, W g^{dino}_\ell\,]\big)$$

- 最后一层卷积**零初始化**，训练起点 $Z_1=Z_0$（不破坏已训练好的基线）。
- 损失：focal + dice；对"掩码内但 $Z_0<$ 阈值"和"掩码外但 $Z_0>$ 阈值"的**难像素**加权 ×3，阈值取源域正常图 $Z_0$ 的 0.99 分位。

### 3.3 Stage-3：跨边界传播门

固定图 $a_{ij}$ 由 DINOv3 最近一层 patch 特征构造（见 §4）。每条边 $i\to j$ 的输入描述子为：

$$\phi_{ij}=\Big[\,\cos_\ell(f_i,f_j)\ (\ell\in\{6,12,18,24\}),\ \ \|\Delta p_{ij}\|,\ \ |z_i-z_j|\,\Big]$$

经 3 层 MLP（GELU）输出 $g_{ij}=\sigma(\cdot)\in[0,1]$。

**边标签**（由源域掩码在 patch 网格上的缺陷面积占比得到）：

| 端 i / 端 j | 标签 | 含义 |
|---|---|---|
| 缺陷 / 缺陷 | 1 | 同类，可共享证据 |
| 正常 / 正常 | 1 | 同类，可共享证据 |
| 正常 / 缺陷 | 0 | 跨边界，**禁止**共享证据 |
| 其他（模糊） | 忽略 | 不参与损失 |

缺陷判定：占比 ≥5%；正常判定：≤0.5%。

损失：

$$\mathcal{L}=\mathcal{L}_{focal+dice}(\hat{Z},\,\text{mask})+0.2\cdot\mathcal{L}_{BCE}^{balanced}(g,\text{label})$$

其中边 BCE **类平衡**（label-0 与 label-1 各占 0.5 权重），因为源域中"同属正常"的边约 7800 条、跨边界边仅约 280 条；不做平衡门会直接塌缩到全 1。

---

## 4. 图构造与传播公式

**固定邻接图** `build_edges`：

1. 取 DINOv3 指定层（默认最后一层）的 patch 特征，$L_2$ 归一化；
2. 在每点 $5\times5$ 窗口内按余弦相似度取 **top-8** 邻居；
3. 边权 $a_{ij}=\mathrm{softmax}(\cos_{ij}/0.1)$。

**传播**（固定图 = A1/B1；学到的门 = A2/B2）：

$$Z'(i)=Z_i+\alpha\sum_{j\in\mathcal{N}(i)}a_{ij}\,g_{ij}\,(Z_j-Z_i),\qquad \alpha=0.3,\ g_{ij}\equiv1\ \text{(固定)}$$

实现细节：传播在 patch 网格上进行，双线性插值上采样回输入分辨率后计算指标。

---

## 5. 数据协议

`zero_shot/manifest.py` 显式物化清单，避免任何隐式读取：

| 划分 | 内容 |
|---|---|
| source train | VisA 官方 train 正常图 + 重分测试集的 80%（按 类×正常/异常 分层，seed 42） |
| source val | 重分测试集剩余 20%（分层） |
| target eval | 目标数据集官方 test，原样使用 |

- 源域划分只用于训练/选模；目标域测试集**不参与任何训练、不建库、不做聚合**。
- 清单与种子写入 JSON，可复现。

---

## 6. 推理：单图独立 + 六组

每个目标图只做一次 CLIP 前向 + 一次 DINOv3 前向，然后按变体生成像素图：

| 组 | 像素图 | 说明 |
|---|---|---|
| **A0** | $Z_0$ | CLIP 基线（无传播） |
| **A1** | $\mathrm{prop}(Z_0)$ | 固定图传播，**零训练** |
| **A2** | $\mathrm{gate}(Z_0)$ | 学到的门控传播 |
| **B0** | $Z_1=Z_0+\Delta$ | DINO 局部校正 |
| **B1** | $\mathrm{prop}(Z_1)$ | 固定图传播 |
| **B2** | $\mathrm{gate}(Z_1)$ | 学到的门控传播 |

图像级分数六组一律取 $\mathrm{top1\%}(Z_0)$，因此**图像级指标六组相同**，是刻意的对照设计。

---

## 7. 实验结果（跨域 VisA → MVTec，15 类，1725 张测试图）

### 7.1 六组主表

| 组 | 像素 AUROC | 像素 F1 | 像素 AP | AUPRO | 图像 AUROC | 图像 F1 | 图像 AP |
|---|---|---|---|---|---|---|---|
| A0 | 89.8 | 44.0 | 41.5 | 85.0 | 89.5 | 91.1 | 95.1 |
| **A1** | **91.2** | **47.5** | **46.7** | **86.5** | 89.5 | 91.1 | 95.1 |
| A2 | 91.1 | 47.1 | 46.3 | 86.4 | 89.5 | 91.1 | 95.1 |
| B0 | 89.5 | 43.5 | 42.2 | 84.5 | 89.5 | 91.1 | 95.1 |
| B1 | 90.6 | 47.0 | 46.5 | 85.5 | 89.5 | 91.1 | 95.1 |
| B2 | 90.5 | 46.7 | 46.1 | 85.4 | 89.5 | 91.1 | 95.1 |

AUPRO 在多组固定 FPR 区间 $[0,0.30]$ 上积分（`zero_shot/metrics.py::cal_aupro_fixed`）。

### 7.2 A1 相对 A0 的逐类像素 AP（10/15 提升）

| 类别 | A0 | A1 | ΔAP |
|---|---|---|---|
| zipper | 49.4 | **65.8** | **+16.4** |
| toothbrush | 31.9 | 40.6 | +8.7 |
| tile | 66.6 | 74.8 | +8.3 |
| carpet | 62.5 | 69.9 | +7.4 |
| bottle | 51.8 | 58.9 | +7.1 |
| wood | 66.3 | 73.1 | +6.9 |
| pill | 18.4 | 24.5 | +6.0 |
| capsule | 35.0 | 39.5 | +4.6 |
| grid | 37.4 | 40.5 | +3.1 |
| cable | 13.2 | 16.1 | +3.0 |
| hazelnut | 47.8 | 49.8 | +2.0 |
| leather | 63.5 | 65.9 | +2.4 |
| transistor | 12.3 | 13.9 | +1.5 |
| screw | 41.6 | 42.5 | +0.9 |
| metal_nut | 25.2 | 25.1 | −0.0 |

无任何类别下降。

---

## 8. 分析与结论

1. **A1 是稳健的赢家，且零训练。** 把 $Z_0$ 在 DINOv3 的 5×5 局部图上做软传播，像素 AP +5.2、AUROC +1.4、F1 +3.5、AUPRO +1.5，图像级完全不受影响。这说明"邻域证据共享"这一先验本身是有效的、可跨域的。
2. **A2 ≈ A1：逐边门未带来额外收益。** 源域边标签极度不平衡（同类正常边 ≈7800 : 跨边界边 ≈280），即便加入类平衡 BCE，学到的门均值仍在 0.93 附近（0.69–0.99），等于恒等传播。逐边 MLP 在当前标签下学不出边界判别。
3. **B0/B1/B2 中性略低。** Stage-2 校正头只做了 3 epoch / 600 图 的 pilot；其 $\Delta$ 在跨域时基本是噪声（B0 比 A0 低 0.1 AUROC），B1 也略低于 A1。需要按方案默认（10 epoch / 2000 图）正式训练后才能公平判断"$B_0>A_0$"。
4. **正确性校验。** A0 = 89.8/44.0/41.5 与旧离线探针 `zero_shot_probe/clip_raw` 完全一致；打乱评测顺序后诊断完全一致（单图独立成立）。
5. **像素 AP 无法体现门的边界作用。** 需要方案 §5 的边界类指标（boundary F1、跨边界假阳、小缺陷召回）才能判断 A2 是否有存在价值。

---

## 9. 复现

环境：conda `visualad`（`/media/lenovo/sda7/conda/envs/visualad/bin/python`），单张 RTX 3090。

```bash
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
MVT=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth

# 1) 物化源域/目标域清单（首次运行会自动生成）
$PY zero_shot/manifest.py --source_root $VIS --target_root $MVT \
    --out_dir zero_shot/manifests --seed 42

# 2) Stage-2 校正头（方案默认训练；pilot 用 --epochs 3 --max_train 600）
$PY zero_shot/train_correction.py --checkpoint $CKPT \
    --source_root $VIS --manifest zero_shot/manifests/source.json \
    --epochs 10 --max_train 2000 --out experiment/zs_stage2

# 3) Stage-3 边门（在 Z0 上训练）
$PY zero_shot/train_gate.py --checkpoint $CKPT \
    --source_root $VIS --manifest zero_shot/manifests/source.json \
    --epochs 8 --max_train 2000 --out experiment/zs_stage3

# 4) 跨域评测（六组）
for v in a0 a1 a2 b0 b1 b2; do
  $PY zero_shot/eval.py --checkpoint $CKPT --variant $v \
      --target_root $MVT --out experiment/zs_eval/mvtec_$v \
      --head_ckpt experiment/zs_stage2/head_best.pth \
      --gate_ckpt experiment/zs_stage3/gate_best.pth
done
```

> 注：`a0/a1` 不需要 head/gate；`b*` 需要 `head_ckpt`；`a2/b2` 需要 `gate_ckpt`。
> `experiment/zs_eval/mvtec_{a0..b2}/results.json` 是本文表格的数据源。

---

## 10. 文件索引

| 文件 | 作用 |
|---|---|
| `zero_shot/scorer.py` | CLIP 冻结前向，逐层异常图 → $Z_0$ |
| `zero_shot/dino_extractor.py` | DINOv3 patch 特征（经 `utils/dino_memory.DINOv3PatchFeatures` 的 CLIP→DINO 归一化） |
| `zero_shot/graph.py` | 固定邻接图 `build_edges`、传播 `propagate` / `propagate_map` |
| `zero_shot/correction.py` | `LocalCorrectionHead`、focal+dice 损失 |
| `zero_shot/gate.py` | `EdgeGateMLP`、边描述子、边标签、类平衡 BCE |
| `zero_shot/train_correction.py` | Stage-2 训练脚本 |
| `zero_shot/train_gate.py` | Stage-3 训练脚本 |
| `zero_shot/eval.py` | a0…b2 六组评测，写 `results.json` |
| `zero_shot/manifest.py` | 源域/目标域显式清单、`ManifestDataset` |
| `zero_shot/metrics.py` | 像素/图像指标、固定区间 AUPRO |
| `zero_shot/manifests/source.json` | 源域 train/val 清单（seed 42） |
| `experiment/run_zs_a0a1.sh`、`run_zs_b01.sh` | 全量评测串行脚本 |
| `experiment/zs_eval/mvtec_*/results.json` | 六组完整结果（含逐类与诊断） |

---

## 11. 局限与下一步

- **不是严格 zero-shot**：CLIP 分支在目标域零样本，但 Stage-2/3 模块在源域有监督训练；全流程不接触目标域正常样本。准确说法是"无目标参考样本的源域监督跨域检测"。
- **学习模块尚无机证据收益**：A2 要优于 A1，必须解决边标签不平衡。候选方案：节点级边界头 $g_{ij}=1-\max(b_i,b_j)$、按类别/尺度重采样边、或直接学习"停止传播"的节点掩码。
- **Stage-2 需正式训练**（10 epoch / 2000 图）才能判定 $B_0$ 相对 $A_0$ 的贡献。
- **指标缺口**：边界 F1 / 跨边界假阳 / 小缺陷召回尚未实现，而它们正是门控设计的动机。
- **单方向**：目前只做了 VisA→MVTec；MVTec→VisA 与多随机种子（42/111/2026）仍待补。

## 12. VisualAD 对标配置

图像级和像素级使用同一张输入图的特征，分别选择评分方式。所有拟合和配置选择在源域完成，目标域评测使用冻结的配置。

早期对标配置见[历史框架图](https://github.com/Pengzhan-debug/visualdinov3/blob/2d4b34dd1d074430593767451022b10f3279f9e1/docs/visualdinov3-model-framework.png)。

- CLIP 推理默认恢复检查点中的 `ln_post`。原六组结果使用 `--legacy_ln_post` 复现。
- A1 默认保留原图传播方式 `replace`。切换 `--propagation` 可以测试纯重采样 `resample`、相同窗口与邻居数的空间平均增量 `spatial`、DINO 相似度传播增量 `residual`。两个增量模式将网格上的变化量上采样后加回原热图。
- `--score_ablation` 在同一次前向中记录 Z₀ 与最终热图的 Top 0.25%、1%、4%，以及最终热图的局部窗口峰值。图像分数默认仍为 Z₀ 的 Top 1%。`regional` 融合原始分数与最终热图统计量，`joint` 另外加入 CLIP CLS 特征，二者都通过 `train_image_head` 用源域图像标签拟合。
- `--pro_mode visualad` 使用对方公开的阈值扫描与 FPR 归一化方式。`fixed` 保留原实验的固定区间 AUPRO。论文基线和候选使用同一份指标实现及掩膜处理。

在仓库根目录运行以下示例。令 `CKPT` 指向仅用 VisA 源域训练划分得到的检查点，`VIS` 和 `MVT` 分别指向数据根目录。官方 VisualAD 检查点可用于单独复跑论文基线。

```bash
python -m zero_shot.manifest --source_root "$VIS" --out_dir experiment/zs_visualad/manifests
SOURCE=experiment/zs_visualad/manifests/source.json

python -m zero_shot.eval --checkpoint "$CKPT" --target_root "$VIS" \
  --manifest "$SOURCE" --split val --variant a0 --pro_mode visualad \
  --out experiment/zs_visualad/source_a0

# 在源域比较像素传播，然后用源域训练图拟合所选像素方案的图像分数
for PROP in replace resample spatial residual; do
  python -m zero_shot.eval --checkpoint "$CKPT" --target_root "$VIS" \
    --manifest "$SOURCE" --split val --variant a1 --propagation "$PROP" \
    --score_ablation --pro_mode visualad --out "experiment/zs_visualad/source_$PROP"
done

# residual 为示例。把 PROP、ALPHA 和 SCORE 换成源域验证选定的值
PROP=residual
ALPHA=0.3
HEAD=experiment/zs_visualad/image_head
python -m zero_shot.train_image_head --checkpoint "$CKPT" --source_root "$VIS" \
  --manifest "$SOURCE" --propagation "$PROP" --alpha "$ALPHA" --out "$HEAD"
python -m zero_shot.eval --checkpoint "$CKPT" --target_root "$VIS" \
  --manifest "$SOURCE" --split val --variant a1 --propagation "$PROP" --alpha "$ALPHA" \
  --image_head "$HEAD/image_head.json" --score_ablation --pro_mode visualad \
  --out experiment/zs_visualad/source_image_scores

SCORE=joint
python -m zero_shot.eval --checkpoint "$CKPT" --target_root "$MVT" \
  --variant a1 --propagation "$PROP" --alpha "$ALPHA" --image_score "$SCORE" \
  --image_head "$HEAD/image_head.json" --pro_mode visualad --out experiment/zs_visualad/mvtec_candidate
```

对标时报告同一次目标评估的图像 AUROC、F1-max、AP 和像素 AUROC、F1-max、AP、PRO。上述配置的目标域指标待运行。

## 13. 独立局部异常证据与图像关系评分实现

### 训练与推理

| 组件 | 实现 | 监督 |
|---|---|---|
| 局部异常头 | 默认取冻结 DINOv3 第 12、18 层，各用 `1×1 → GELU → 1×1` 预测同网格异常 logits 后求均值。它产生单独的热图和 Top 1% patch 分数。 | 图像分数用源域同类正常／异常对训练。像素损失用完整分辨率掩膜，CLIP 低分缺陷和高分正常像素在 Focal 项默认权重为 3，Dice 等权。缺失有效掩膜的异常图只参与排序。 |
| 等规模 CLIP 对照 | `--patch_input clip` 将同层 CLIP SAF 网格对齐到 DINO 网格，再用相同的局部头与损失。ViT-L 两支通道都是 1024。 | 同一训练预算与种子。比较局部贡献时只启用局部分数或局部像素残差。 |
| 关系评分头 | 将 DINOv3 最深一层汇聚为有序的 4×4 区域 token，加入可训练位置编码和汇聚 token，经一层 Transformer 输出整图 logit。 | 同类真实异常图应排在正常图前。正常图的区域 token 做交换或复制后，扰动图也应排在原图前。扰动在特征上完成。 |

`train_evidence` 按类从源域 train 留出正常图用于阈值及分数校准，默认最多每类 8 张。其余图按类均匀采样正常／异常对。冻结两支骨干，默认训练 5 轮，每轮 400 对。归一化统计和权重一起保存到 `evidence.pth`。源域 val 用来比较候选，目标端没有拟合步骤。

设 `z0` 是原始图像分数，`patch` 和 `relation` 是两个新头分数，波浪线表示用源域正常统计标准化。新图像分数为 `~z0 + patch_weight × ~patch + relation_weight × ~relation`。像素分数为 A1 热图加上 `pixel_weight ×` 标准化后的局部热图，关系分数只用于图像级。默认所有新权重为 0；选择新评分需显式指定 `--image_score evidence`。保存的检查点校验 CLIP 权重哈希和基础评分配置。

### 源域消融

以下命令在仓库根目录执行。`VIS`、`MVT`、`CKPT` 分别指向 VisA、MVTec AD 和使用 VisA 源域 train 拟合的 VisualAD 权重。运行环境使用原项目的 PyTorch、timm、torchvision、SciPy 和 scikit-image。

```bash
OUT=experiment/zs_evidence
python -m zero_shot.manifest --source_root "$VIS" --out_dir "$OUT/manifests"
MAN="$OUT/manifests/source.json"

for INPUT in dino clip; do
  python -m zero_shot.train_evidence --checkpoint "$CKPT" --source_root "$VIS" \
    --manifest "$MAN" --patch_input "$INPUT" --out "$OUT/$INPUT"
done

SRC=(--checkpoint "$CKPT" --target_root "$VIS" --manifest "$MAN" --split val \
     --variant a1 --propagation replace --pro_mode visualad)
HEAD="$OUT/dino/evidence.pth"

# 单次前向同时记录原始 Top 1%、Top 0.25%、独立局部分数和独立关系分数
python -m zero_shot.eval "${SRC[@]}" --evidence_ckpt "$HEAD" \
  --score_ablation --out "$OUT/source_components"

# 图像分数消融示例。权重只是源域候选，不代表最终选型
python -m zero_shot.eval "${SRC[@]}" --evidence_ckpt "$HEAD" --image_score evidence \
  --patch_weight 0.25 --out "$OUT/source_patch"
python -m zero_shot.eval "${SRC[@]}" --evidence_ckpt "$HEAD" --image_score evidence \
  --relation_weight 0.25 --out "$OUT/source_relation"
python -m zero_shot.eval "${SRC[@]}" --evidence_ckpt "$HEAD" --image_score evidence \
  --patch_weight 0.25 --relation_weight 0.25 --out "$OUT/source_both"

# 同参数量的 CLIP-only 局部证据对照；关系权重保持为 0
python -m zero_shot.eval "${SRC[@]}" --evidence_ckpt "$OUT/clip/evidence.pth" \
  --image_score evidence --patch_weight 0.25 --out "$OUT/source_clip_patch"

# 像素消融。对照原 A1、resample、spatial、residual，并独立改变 pixel_weight
python -m zero_shot.eval "${SRC[@]}" --evidence_ckpt "$HEAD" --pixel_weight 0.5 \
  --calibrate_regions --out "$OUT/source_pixel_calibration"

# 理想边界诊断，只允许在源域 val 上启用
python -m zero_shot.eval "${SRC[@]}" --oracle_boundary --calibrate_regions \
  --out "$OUT/source_oracle_calibration"
python -m zero_shot.eval "${SRC[@]}" --oracle_boundary \
  --region_thresholds "$OUT/source_oracle_calibration/results.json" --out "$OUT/source_oracle"
```

边界诊断把真值掩膜下采样到 DINO 网格，只关闭明确跨越正常与缺陷 patch 的边。与同传播模式、同 \(\alpha\) 的 A1 比较。普通 A1 也可用 `--calibrate_regions` 和 `--region_thresholds` 依次得到相同格式的诊断。

### 冻结后评估目标域

按源域验证选择图像权重与像素权重。下例假定源域选中了上面示例的 `replace`、局部和关系权重各 0.25、像素权重 0.5。若实际选择不同的像素配置，用它重做源域阈值校准。

```bash
python -m zero_shot.eval --checkpoint "$CKPT" --target_root "$MVT" --variant a1 \
  --propagation replace --pro_mode visualad --evidence_ckpt "$HEAD" --image_score evidence \
  --patch_weight 0.25 --relation_weight 0.25 --pixel_weight 0.5 \
  --region_thresholds "$OUT/source_pixel_calibration/results.json" \
  --out "$OUT/mvtec_selected"
```

- `mean` 为已有类别宏平均指标。首先比较同一配置的图像 AUROC/AP、像素 AP/PRO。
- `image_score_ablation` 记录候选分数的指标。用于源域比较，避免按目标结果重新选权重。
- `region_audit` 在固定源域阈值下统计八连通缺陷的召回、A0 漏检找回率、已检出区域丢失率和面积小于图像 0.5% 的缺陷召回。缺陷覆盖达到 25% 算检出。边界 F1 使用 2 像素容差，统计 A0 已检出区域的外接框向外扩 8 像素，另报告该范围内的背景误报率。
- `--holdout_classes` 可让新头排除指定源域类别，再用 `eval --classes` 做留类验证。完全留类实验还需要阶段一检查点排除相同类别。

实现状态和实验数值分别记录。提交上述实现后用 GPU 训练并评估，才能判断 `flip`、`misplaced` 等子型的改善以及图像级和像素级是否同时提升。

## 14. 固定双头图像分数后的像素消融

上一轮 VisA → MVTec 在局部和关系权重各为 0.25 时，图像 AUROC / F1-max / AP 为 92.51 / 93.52 / 96.92。像素端沿用原 A1，AP 46.71，PRO 86.43。本轮复用同一份 VisualAD 检查点和 `evidence.pth`，只比较像素传播方式与局部残差权重。

### 运行与选型

默认在 VisA 验证集上比较 `replace`、`residual` 与权重 0、0.10、0.25、0.50 的八组组合。基准为 `replace + 0`。每组用该验证集正常图的 99% 分位数校准区域阈值，并在同一次模型前向后计算区域指标。校准时每张图按步长 4 采样分数，计算诊断时使用完整热图。中间热图按类别暂存，运行结束后清理。

1. 允许源域像素 AP 相对基准最多下降 0.10 个百分点，要求 PRO 至少达到基准。
2. 在距最佳 PRO 不超过 0.10 个百分点的候选中，优先选边界附近背景误报率最低的。误报率相同再看小缺陷召回、PRO 和 AP。
3. 记录源域全部候选与选中配置，然后在 MVTec 上评估基准与选中项。两次评估逐图核对双头图像分数。阈值沿用各自的 VisA 校准结果。

在仓库根目录运行。沿用上轮的 Python 环境、数据路径和 VisA 检查点：

```bash
python -m zero_shot.pixel_sweep \
  --checkpoint "$CKPT" \
  --evidence_ckpt experiment/zs_evidence/dino/evidence.pth \
  --source_root "$VIS" --source_manifest zero_shot/manifests/source.json \
  --target_root "$MVT" --out experiment/zs_pixel_sweep
```

`--source_only` 只跑源域并写出选型，随后使用同一命令且省略该参数即可接着跑目标域。重复运行会检查检查点与源域清单的哈希，复用配置匹配且记录完整的结果。`selection.json` 保存源域决定，`target_comparison.json` 保存目标域配对差值。图像级差值应为 0，像素比较重点看 PRO、AP、小缺陷召回和边界误报。改动 `--weights`、`--ap_slack_pp` 或 `--pro_tie_pp` 时使用独立输出目录，并在目标域运行前确定取值。

### 完成这一轮之后

- **如果 PRO 上升且 AP、小缺陷召回保持**，固定最终方法，在同一评估口径下复跑 VisualAD 官方检查点，并做独立的 MVTec → VisA 反向实验。反向要重新用 MVTec 源域训练两头、校准阈值及选型。随后至少用三个源域训练种子报告均值与标准差。
- **如果 PRO 仍受边界外溢限制**，用 `--oracle_boundary --calibrate_regions --audit_calibrated_regions` 在源域完整比较原传播与理想跨界阻断。根据边界误报和丢失的小缺陷，决定是限制跨界传播，还是改进高分辨率局部异常头的补漏能力。图像级双头分数继续作为固定对照。

## 15. 跨域对照与多尺度关系头

固定 VisA 源域训练的检查点和 `replace + 0.50` 像素配置。当前 MVTec AD 基线的图像 AUROC、像素 AUROC、像素 AP 和 PRO 分别为 92.51、91.75、47.89、87.46。下列流程用同一评估器评估官方 VisualAD、当前模型以及经源域验证选出的关系头。换目标数据集时复用同一份 VisA 选型与权重。

### 统一评测与等误报率诊断

在 GPU 机器的仓库根目录执行。`OFFICIAL` 指向 [VisualAD 官方仓库](https://github.com/7HHHHH/VisualAD#3-pre-trained-weights)发布的 VisA → 其他数据集 CLIP 权重。

```bash
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
HEAD=experiment/zs_evidence/dino/evidence.pth
MAN=zero_shot/manifests/source.json
OFFICIAL=/path/to/VisualAD/weight/train_on_visa/CLIP.pth
VIS=/path/to/visa
TARGET=/path/to/mvtec
OUT=experiment/zs_cross_domain

EVAL=(--official_checkpoint "$OFFICIAL" --checkpoint "$CKPT" --evidence_ckpt "$HEAD"
      --target_root "$TARGET" --out "$OUT/mvtec")
python -m zero_shot.cross_domain "${EVAL[@]}"
```

两组使用同一测试清单、最近邻掩码缩放和指标实现，脚本核对分辨率和逐图路径。官方权重一组沿用官方推理的四层热图求和、`sigma=4` 平滑及平滑后 Top 1% 图像分数。`comparison.json` 中的 `pixel_diagnostics` 比较关闭与开启 `0.50` 残差。它在每种热图的背景像素上用步长 4 采样估计 1% 和 4% FPR 的阈值，再在完整分辨率上报告实际 FPR、大小缺陷召回和同一批参考区域的边界 F1。这里的目标域阈值只用于离线诊断。后续若测试边界门，在 VisA 上选型，可用同一功能比较源域工作点：

```bash
python -m zero_shot.eval --checkpoint "$CKPT" --evidence_ckpt "$HEAD" \
  --target_root "$VIS" --manifest "$MAN" --split val --variant a1 --pro_mode visualad \
  --pixel_weight 0.50 --matched_fpr 0.01 0.04 --out "$OUT/source_pixel_diagnostics"
```

### 源域留类消融与跨域复测

对照 `4×4` 与 `4×4 + 8×8`，共用冻结 DINOv3 特征、训练配对和训练损失。两个关系头从同一组基础参数初始化，并用相同的粗区域交换或复制扰动训练。两组保留现有局部头参数及其校准值，只重新拟合关系头及其分数校准。示例的三个 VisA 类别在新关系头的训练和校准中均留出。复用的检查点来自之前的完整源域训练，留类衡量新关系头在冻结特征上的泛化。

```bash
python -m zero_shot.train_relation --evidence_ckpt "$HEAD" --source_root "$VIS" \
  --manifest "$MAN" --holdout_classes capsules macaroni2 pcb2 --out "$OUT/relation"
python -m zero_shot.cross_domain "${EVAL[@]}" --relation_selection "$OUT/relation/selection.json"
```

若多尺度关系头在留类的宏平均 AUROC 上提升且 AP 持平或提升，才用它评估目标域，否则保留现有模型。`selection.json` 记录留类逐类指标和选型。第二次统一评测复用相同输入下的官方与当前基线结果，并校验仅改关系头时逐类像素图的 SHA-256 一致。换目标域时改 `--target_root` 和 `--out`，也可用 `--target_manifest` 提供现有的 `eval` 清单。边界门和最终组合消融按源域等 FPR 结果决定。

## 16. 结构难例关系头与正向像素残差门控

本轮从 MVTec AD 的图像 AUROC 92.51、像素 AUROC 91.75、像素 AP 47.89、PRO 87.46 出发。图像端保留 `4×4` 关系特征。像素端把 VisA 中选中的门控强度用于跨域推理。目标数据集只提供测试数据。

### 模型框架

```mermaid
flowchart TB
    subgraph Source["源域 VisA 训练和选型"]
        normal["VisA 正常图"] --> synth["局部翻转 · 邻块换位 · 相似区域替换"]
        synth --> train["冻结 DINOv3 提取特征，训练 4×4 关系头"]
        real["同类正常和真实异常图"] --> train
        train --> selectR["留类验证选关系头"]
        vis["VisA 验证图和掩码"] --> selectG["等 FPR 选门控强度 λ"]
    end
    subgraph Target["目标域单图推理"]
        x["输入图像"] --> clip["冻结 VisualAD / CLIP"]
        x --> dino["冻结 DINOv3"]
        clip --> z0["基础异常图 Z0"]
        dino --> rel["4×4 关系头"]
        dino --> local["冻结局部头"]
        z0 --> image["图像分数 · Top 1% Z0 + 双头证据"]
        rel --> image
        local --> image
        z0 --> prop["A1 图传播"]
        dino --> prop
        dino --> gate["邻域支持门 · 仅衰减正残差"]
        local --> gate
        prop --> pixel["像素图 · A1 + 0.50 × 门控残差"]
        gate --> pixel
    end
    selectR -.-> rel
    selectG -.-> gate
```

**图像端。** 两个 `4×4` 关系头共享初始化、真实训练对、排序损失和校准方法。对照沿用随机特征区域交换或复制，候选改为图像空间的结构扰动，并用冻结 DINOv3 重新编码扰动图。锚点从四个中央网格随机选取，替换供体从 DINOv3 余弦相似度最高的三个非自身区域抽取，边缘做渐变融合。排序损失要求真实异常、扰动正常图均高于其正常对照。留类 AUROC 上升且 AP 持平或上升时选候选。局部头、像素校准和 `0.25 / 0.25` 图像融合权重继续使用当前版本。

**像素端。** 记标准化局部残差为 `R`，从 DINOv3 的 `3×3` 邻域取四个最相似 patch，按相似度加权计算邻居正残差与中心正残差之比，将比值限制在 `[0,1]` 得到支持度 `s`。门控强度为 `λ`，高分辨率门值 `g` 由 `1 − λ(1 − s)` 双线性上采样而来。最终热图为 `A1 + 0.50 × [min(R,0) + g × max(R,0)]`。

VisA 比较 `λ=0 / 0.25 / 0.50`。相对无门的 `0.50` 残差，像素 AUROC、AP 和 PRO 各允许最多下降 0.10 个百分点，小缺陷召回在 1% 和 4% FPR 附近各允许最多下降 0.50 个百分点。1% 工作点要求边界 F1 提升且边界背景误报率持平或下降。合格候选优先取 1% 工作点边界 F1 最高者。无候选通过时使用 `λ=0`。等 FPR 阈值只用于离线诊断。

### GPU 运行顺序

从上一轮命令复用 `CKPT`、`HEAD`、`MAN`、`VIS` 和 `TARGET`，以下使用新的输出目录。

```bash
RUN=experiment/zs_structured_residual
EVAL=(--checkpoint "$CKPT" --evidence_ckpt "$HEAD" --target_root "$TARGET" --out "$RUN/mvtec")

python -m zero_shot.train_relation --evidence_ckpt "$HEAD" --source_root "$VIS" \
  --manifest "$MAN" --holdout_classes capsules macaroni2 pcb2 --structured_negatives \
  --out "$RUN/relation"
python -m zero_shot.cross_domain "${EVAL[@]}" --relation_selection "$RUN/relation/selection.json"

python -m zero_shot.gate_sweep --checkpoint "$CKPT" --evidence_ckpt "$HEAD" \
  --source_root "$VIS" --source_manifest "$MAN" --out "$RUN/pixel"
python -m zero_shot.cross_domain "${EVAL[@]}" --relation_selection "$RUN/relation/selection.json" \
  --pixel_selection "$RUN/pixel/selection.json"
```

`comparison.json` 记录与当前模型的配对差值。仅更新关系头时核对逐类像素图哈希，加像素门时逐图核对图像分数。换目标数据集时复用两份源域 `selection.json`，更新目标路径与输出路径。正式对照可另加 `--official_checkpoint "$OFFICIAL" --official_sha256 fed8ed5e0973e9adb53a2c91e066eb5ba3f9a42fbf80f115a26998629d1f0a5b`，这会在评估前校验公开的 [VisualAD VisA 权重](https://github.com/7HHHHH/VisualAD/blob/main/weight/train_on_visa/CLIP.pth)。

## 17. 重叠窗口与同折关系分数融合

本轮使用 VisA 已训练的权重，在 MVTec AD 进行第一轮跨域复测。基线为结构难例 `4×4` 关系头、A1 图传播和权重为 0.50 的整图局部残差。上轮同口径 MVTec AD 基线为图像 AUROC **92.6544%**、像素 AUROC **91.7512%**、像素 AP **47.8915%**、PRO **87.4598%**。本轮在同一测试清单上重跑基线。

```mermaid
flowchart LR
    X["原始输入图"] --> Full["整图视觉特征"]
    X --> Crop["四个重叠窗口"]
    Full --> CLIP["VisualAD 基础热图 Z0"]
    Full --> Local["DINOv3 + 冻结局部头"]
    Full --> Relations["DINOv3 + 两个 4×4 关系头"]
    Crop --> Tile["同一 DINOv3 和局部头"]
    Tile --> Stitch["回投、中心加权拼接、源域标准化"]
    CLIP --> A1["A1 图传播"]
    A1 --> Pixel["像素热图"]
    Local --> Pixel
    Stitch --> Pixel
    CLIP --> Image["图像分数"]
    Local --> Image
    Relations --> Image
```

1. **像素窗口。** 从原始图像四角裁切，每个窗口的宽和高约为原图的 2/3。窗口分别缩放到模型输入大小，用冻结 DINOv3 和冻结局部头得到 logits，回投到整图热图坐标后按窗口中心加权平均。用 VisA 训练集每类最多 8 张正常图拟合窗口残差的均值和标准差。像素热图为 `A1 + 0.50 × [(1 − β) R_global + β R_window]`。保持正向残差门关闭。VisA 验证比较 `β=0 / 0.25 / 0.50`，要求像素 AUROC 上升且像素 AP、PRO 均持平或上升，无合格候选时保留 `β=0`。记录 1% 和 4% 背景 FPR 下的小缺陷召回，阈值用于离线诊断。
2. **图像关系融合。** 同一组 `4×4` DINO 区域特征输入同折训练的随机扰动头和结构难例头。两个输出用各自在 VisA 正常图上拟合的统计量标准化，再按 `Q = (1 − α) Q_random + α Q_structured` 加权。图像分数为 `S0 + 0.25 × P + 0.25 × Q`。在 VisA 留类 `capsules / macaroni2 / pcb2` 上对关系分数比较 `α=0 / 0.25 / 0.50 / 0.75 / 1`。留类宏平均 AUROC 上升且 AP 持平或上升才采用新权重，无合格候选时保留 `α=1`。
3. **目标域验收。** 应用源域选出的权重，配对比较基线和通过源域筛选的分支。两项均启用时额外评估组合版。逐图核对窗口分支保持图像分数，逐类用 SHA-256 核对关系分支保持热图。组合版图像和像素 AUROC 都需严格上升，像素 AP 和 PRO 均需持平或上升。MVTec 指标用于验收和诊断。

### GPU 运行顺序

在上轮 GPU 仓库的根目录执行。沿用第 15 节中的 `CKPT`、`VIS`、`TARGET`、`MAN`。保留第 16 节同一次训练的 `4x4.pth` 和 `4x4_structured.pth`，放在对应的 `selection.json` 旁。脚本会核对两个权重的 SHA-256。Git 跟踪了选型 JSON 和测试清单，权重文件沿用 GPU 机器上的副本。

```bash
PREV=experiment/zs_structured_residual
RUN=experiment/zs_window_relation
ARGS=(--checkpoint "$CKPT" --relation_selection "$PREV/relation/selection.json"
      --source_root "$VIS" --source_manifest "$MAN" --source_out "$RUN/source"
      --target_root "$TARGET" --target_manifest "$PREV/mvtec/target_manifest.json"
      --out "$RUN/mvtec")

python -m zero_shot.iterate "${ARGS[@]}" --window_only
python -m zero_shot.iterate "${ARGS[@]}"
```

第一条先在 MVTec 跑像素阶段，第二条复用已有结果，补全图像融合和组合结果。主要结果写入 `experiment/zs_window_relation/mvtec/comparison.json`，包含宏平均、百分点差值、等 FPR 诊断和最终验收结论 `passed`。各变体的 `results.json` 保存逐类指标和逐图分数，源域校准及选型写入 `experiment/zs_window_relation/source/`。

后续跨到医学数据时，沿用 `--source_out` 中的 VisA 选型，另传医学数据的 `--target_root`、独立 `--out` 和自备的 `--target_manifest`。清单的 `eval` 条目沿用 `img_path`、`mask_path`、`anomaly` 和 `cls_name`。图像与像素联合评估需要异常图的像素掩码，本轮只执行 MVTec 路线。

## 18. 带位置监督的结构异常热图

第 17 节保留的 MVTec AD 基线为图像 AUROC 92.6544%、像素 AUROC 91.7512%、像素 AP 47.8915%、PRO 87.4598%。本轮冻结原有 VisualAD、DINOv3、整图局部头、结构关系头和 A1 图传播，新增一个结构定位头。

### 新结构定位头

定位头读取冻结 DINOv3 的第 18、24 层。各层归一化后投影，融合局部特征及其与整图均值的差，再用普通和空洞卷积预测每个 patch 的结构异常 logit。在 VisA 训练正常图上按 `4×4` 或 `6×6` 网格生成局部翻转、相邻块互换及相似块替换。编辑边缘渐变融合，逐像素比较编辑前后的图像以生成掩码。训练同时使用 VisA 真实异常掩码、合成编辑掩码和干净正常图。Focal + Dice 学习位置，Top 1% patch 分数的排序损失帮助整图区分。

同一张热图派生两条输出。图像端把热图 Top 1% 标准化后，以 `w_image` 加到原双头图像分数。像素端把上采样后的热图标准化，取正值后以 `w_pixel` 加到原 A1 + 0.50 整图局部残差热图。两套标准化统计量独立在 VisA 训练集预留的正常图上拟合。

### VisA 留类与选型

本轮沿用结构关系头的源域划分。脚本从上轮 `relation/selection.json` 读取类别清单并核对 VisA 清单及结构关系头权重的 SHA-256。

| 阶段 | 使用的数据 |
|---|---|
| 训练新结构头 | VisA `train` 中其余 9 类的正常图、真实异常图，以及仅由这些正常图合成的编辑图 |
| 拟合均值和标准差 | 从这 9 类预留每类 8 张正常图，共 72 张，与新头的训练样本分开 |
| 选择融合权重 | `capsules`、`macaroni2`、`pcb2` 的 `val`，真实图分别为 32、40、40 张 |
| 最终跨域复测 | 上轮同一 MVTec AD 测试清单，使用 VisA 选定的权重 |

三个留出类在新头的训练与校准中完全排除。原有 VisualAD 和整图局部头来自更早的 VisA 训练，新分支的留类结论以这些固定权重为前提。

- **图像权重。** 比较 `0 / 0.10 / 0.25 / 0.50`。真实留类图像的 AUROC 和 AP 需持平或上升。对留类正常图，用独立的固定随机规则和训练未用的 `5×5` 网格生成结构编辑，与同类正常图计算压力测试 AUROC 和 AP。合格候选要求压力测试 AUROC 上升且 AP 持平或上升。无合格候选时使用 0。压力测试是合成验证，真实跨域增益由 MVTec 验收。
- **像素权重。** 比较 `0 / 0.25 / 0.50`，只用真实留类掩码计算像素指标。候选要求像素 AUROC 上升且 AP 和 PRO 持平或上升。无合格候选时使用 0。额外记录约 1% 和 4% 背景 FPR 下的小缺陷召回。
- **MVTec 验收。** 评估基线及 VisA 锁定的权重配置。图像和像素 AUROC 都须严格上升，像素 AP 和 PRO 都须持平或上升。单路通过 VisA 时评估该路，仍按同一目标域验收要求记录。

### GPU 运行命令

使用第 15 节的 `CKPT`、`VIS`、`MAN` 和 `TARGET`。保留第 16 节的 `4x4_structured.pth` 在选型清单旁。复用上轮 MVTec 基线时，脚本核对数据清单和两份权重的哈希及模型评估配置。省略 `--target_baseline` 可以现场重跑基线。

```bash
PREV=experiment/zs_structured_residual
RUN=experiment/zs_structural_map
python -m zero_shot.structure_study \
  --checkpoint "$CKPT" --relation_selection "$PREV/relation/selection.json" \
  --source_root "$VIS" --source_manifest "$MAN" --source_out "$RUN/source" \
  --target_root "$TARGET" --target_manifest "$PREV/mvtec/target_manifest.json" \
  --target_baseline experiment/zs_window_relation/mvtec/baseline --out "$RUN/mvtec"
```

只做 VisA 训练和选型时加 `--source_only`。同一输入下会复用训练完成的权重和已记录的评估。上传 `source/training.json`、`source/selection.json`、`mvtec/comparison.json` 和候选的 `results.json` 即可分析指标和分支收益。后续跨医学数据时继续用同一份 `--source_out`，替换目标路径与 `eval` 清单，使用独立输出路径。

## 19. 结构定位头的层位对照

以第 18 节已经完成的 `18 + 24` 为对照，新训练 `12 + 18`。两组各用两层特征，沿用同一份 VisA 划分、72 张校准正常图、随机种子、训练轮数、头结构、损失和融合权重网格。合成替换在两组训练中都由第 24 层选择供体，验证扰动继续沿用同一规则。图像与像素权重各自在同一套 VisA 留类规则下锁定。

源域先逐个比较相同权重下的真实和合成图像指标、像素指标，并检查 `pcb2` 的真实图像 AUROC 与 AP。MVTec 沿用相同基线和测试清单，比较各自源域选定的配置，报告中标明最终权重是否相同。如果两组最终权重不同，目标差值反映层位和随后选型的合并效果。同权重的层位对照见源域权重网格。

### GPU 运行命令

复用第 18 节的 `CKPT`、`VIS`、`MAN`、`TARGET` 以及上一轮的结果目录。

```bash
PREV=experiment/zs_structured_residual
REF=experiment/zs_structural_map
RUN=experiment/zs_structural_map_12_18

python -m zero_shot.structure_study \
  --checkpoint "$CKPT" --relation_selection "$PREV/relation/selection.json" \
  --source_root "$VIS" --source_manifest "$MAN" --source_out "$RUN/source" \
  --target_root "$TARGET" --target_manifest "$PREV/mvtec/target_manifest.json" \
  --target_baseline experiment/zs_window_relation/mvtec/baseline \
  --layers 12 18 --out "$RUN/mvtec"

python -m zero_shot.compare_structural_layers --reference "$REF" --candidate "$RUN"
```

两个命令都可加 `--source_only`，先得到 `source_layer_comparison.json`。完整运行写出 `layer_comparison.json`，记录同权重 VisA 差值、MVTec 的逐类与平均差值及等误报率诊断。

## 20. SAF 方向边界监督

从 VisA 两阶段完成的 `final_model.pth` 派生等预算对照。两组共享冻结的 CLIP、正常／异常 token、SCA、LayerNorm 和空间细化权重。两组都只优化 SAF，使用完全相同的随机种子、同类正常／异常采样、输入图像和学习率。留出 `capsules`、`macaroni2`、`pcb2` 的全部训练图，真实选型用这三类 Validation 共 112 张图。这里的留类约束作用于本轮 SAF 微调，原底座来自此前的完整 VisA 训练。

| 配置 | 训练 |
|---|---|
| `frozen` | 原两阶段底座，作为复测参考 |
| `control` | 原分割损失（多层 Focal + Dice）与整图 Top 1% BCE |
| `directional` | 与 `control` 相同，额外加权计算方向边界损失 |

方向损失借鉴 Bai 等人在荧光显微图像实验中成对使用水平和垂直导数的思路。计算融合异常图 `sigmoid(Z0)` 与平滑真值掩码各自带符号的水平和垂直差分，只在真值边界两侧默认 7 个像素内比较，用真值梯度总量归一化。全正常图的方向项为零，仍参与原有分割和分类监督。默认方向损失权重为 0.50。方向差分只在训练计算，评估直接使用 VisualAD 原始 `Z0` 各层和及 Top 1% 图像分数。[Bai 等原文](https://www.nature.com/articles/s41467-024-55321-8#Fig4)

### 选型和验收

- VisA 留类用原始 `Z0` 比较三组。方向组的图像 AUROC、图像 AP、像素 AUROC、像素 AP 和 PRO 均需达到两份对照。与等预算组在约 1% 背景 FPR 下配对评估，要求边界 F1 上升、边界背景误报率与小缺陷召回达到对照水平。4% 工作点也记录为诊断。
- 方向组通过 VisA 后，再在固定的 MVTec 测试清单比较三组。相对两份对照均要求图像 AUROC 和像素 AUROC 同时上升，像素 AP 与 PRO 持平或上升。这里评估的是 VisualAD 底座改动。用于后续完整模型时，需要在 VisA 上重新验证与新底座绑定的证据头和分数校准。
- 输出 `source/training.json`、`source/results.json`、`source/selection.json` 和 `mvtec/comparison.json`。MVTec 实际运行后另有 `mvtec/results.json`。两个适配后的标准 VisualAD 权重保存在 `source/control.pth` 和 `source/directional.pth`。同一配置和权重哈希下复用已有结果。

### GPU 运行命令

沿用第 18 节的 `CKPT`、`VIS`、`MAN`、`TARGET`。默认 3 轮、每轮 150 步、每步 2 个同类正常／异常对。加 `--source_only` 可先独立训练并完成 VisA 选型。

```bash
python -m zero_shot.saf_boundary_study \
  --checkpoint "$CKPT" --source_root "$VIS" --source_manifest "$MAN" \
  --target_root "$TARGET" \
  --target_manifest experiment/zs_structured_residual/mvtec/target_manifest.json \
  --out experiment/zs_saf_boundary
```

## 21. SAF 真实难 patch 的原型间隔监督

从相同的两阶段 VisualAD 权重开始，继续使用第 20 节的等预算对照、同类正常／异常配对采样、VisA 留类和 MVTec 清单。两组均只微调 SAF。保留各层分割损失和整图 Top 1% 分类损失，实验组增加原型间隔损失。

对于每个训练对，冻结的原模型在各层原生 patch 网格计算 `d = cos(patch, 异常 token) − cos(patch, 正常 token)`。将真实掩码按面积池化对齐到 patch 网格后，按下面的规则挑选：

- 在异常图中，从掩码覆盖至少 10% 的 patch 选取冻结模型得分最低的最多 8 个。很小的缺陷如果没有达到覆盖门槛，则从覆盖率最高的 patch 中选取。经过缩放后完全没有可见掩码的图继续参与原有监督。
- 从异常图掩码覆盖为零的区域和同类正常图中，各选冻结模型得分最高的最多 8 个 patch。未入选的部分覆盖区域保留给分割监督。
- 实验组用当前 SAF 的原生 patch 分数计算 `max(0, 0.20 + d_normal − d_defect)`，每个有效图像对等权汇总。默认损失权重 0.50。漏检与误报的采样位置由冻结模型决定。推理直接使用原始 `Z0` 与 Top 1% 图像分数。

VisA 留类上，实验组的图像 AUROC、图像 AP、像素 AUROC、像素 AP 和 PRO 均须达到两份对照，图像或像素 AUROC 至少一项超过两份对照，且约 1% FPR 下的小缺陷召回至少达到等预算对照。边界误报和边界 F1 继续报告。通过后在 MVTec 比较原始底座、等预算对照和原型间隔组。目标域要求图像和像素 AUROC 同时提高、像素 AP 和 PRO 持平或上升。

### GPU 运行命令

沿用第 20 节的路径和训练预算，使用独立目录。加 `--source_only` 可先单独跑 VisA。

```bash
python -m zero_shot.saf_boundary_study \
  --objective prototype_margin \
  --checkpoint "$CKPT" --source_root "$VIS" --source_manifest "$MAN" \
  --target_root "$TARGET" \
  --target_manifest experiment/zs_structured_residual/mvtec/target_manifest.json \
  --out experiment/zs_saf_prototype_margin
```

检查 `source/training.json` 中的间隔损失、`source/selection.json` 的通过条件和 `mvtec/comparison.json` 的目标域验收结果。

### 固定配置的 MVTec 探索性复测

对提交 `6465c88` 记录的原型间隔实验做一次补充目标域评估。原 VisA 选型为 `frozen`，原因是原型间隔组的像素 AUROC 比原底座低约 0.071 个百分点。本次直接加载相同的原底座、等预算对照和原型间隔权重。脚本校验权重 SHA-256 和 VisA 记录，并使用之前固定的 MVTec 测试清单、原始 `Z0`、Top 1% 评分与 VisualAD PRO 口径。各组只运行评估。

在保存了第 21 节训练权重的 GPU 仓库执行：

```bash
python -m zero_shot.saf_target_diagnostic \
  --checkpoint "$CKPT" \
  --run_dir experiment/zs_saf_prototype_margin \
  --target_root "$TARGET"
```

`source/control.pth` 和 `source/prototype_margin.pth` 沿用上轮 GPU 训练保存的副本。原 VisA 选型和原 MVTec 报告继续保留在原目录。新结果写入 `experiment/zs_saf_prototype_margin/mvtec_exploratory/`，报告明确标记 `exploratory: true`，记录三组指标、逐类差值及相对等预算组在约 1% 和 4% 背景误报率下的小缺陷召回、边界 F1 和边界附近误报。目标域判据仍是图像与像素 AUROC 同时提升，像素 AP 与 PRO 持平或上升。

## 22. 将 SAF 权重接回 `12+18` 完整模型

| 组别 | SAF 权重 | 对比含义 |
| --- | --- | --- |
| A | 原两阶段 VisualAD 权重 | 复现已部署的完整模型 |
| B | `source/control.pth` | B−A 衡量等预算 SAF 微调的增益 |
| C | `source/prototype_margin.pth` | C−A 衡量完整模型总增益，C−B 衡量原型间隔的额外增益 |

三组共享冻结的 VisualAD/SCA、DINOv3、局部证据头、4×4 关系头、`12+18` 结构定位头和 A1 图传播。先复用局部证据头当时从 VisA 训练类保留的同一批正常图，分别重算三组 `Z0` 图像分数的均值和标准差。确认 A 的统计量与归档一致后，A 使用归档统计量。局部、关系和结构头继续使用各自的原始校准，MVTec 仅用于评估。

- **图像分数**为标准化后的 `Z0` Top 1% 分数，加上权重各为 0.25 的局部和关系分数。
- **像素热图**为 A1 传播后的 `Z0`，加上权重各为 0.50 的局部残差和正向结构残差。A1 使用 DINO 末层、`α=0.3`、`k=8` 和窗口 `5`。

先在 VisA 留类 `capsules`、`macaroni2`、`pcb2` 上核对 A 的逐图分数、逐类指标和约 1% FPR 下的小缺陷召回，再在固定 MVTec 清单上成对比较。MVTec 结果中也复核 A。通过标准为图像 AUROC 和像素 AUROC 都超过已归档的完整模型（92.6544% 和 92.1743%），像素 AP 和 PRO 至少达到 49.0539% 和 88.2109%，小缺陷召回至少达到 551/815（约 1% 背景 FPR）。脚本用完整精度计算。此次评估复用已有测试清单和模型权重，无需训练或搜索融合权重。

### GPU 运行命令

使用上轮 GPU 仓库中的三份 VisualAD 权重、`experiment/zs_structured_residual/relation/4x4_structured.pth` 和 `experiment/zs_structural_map_12_18/source/structural_map.pth`。按实际机器路径设置 `$VIS` 和 `$TARGET`。

```bash
python -m zero_shot.saf_full_model_study \
  --checkpoint experiment/train_visa_split_stage3_6/final_model.pth \
  --source_root "$VIS" --target_root "$TARGET" \
  --out experiment/zs_saf_full_model_swap
```

加 `--source_only` 可先单独跑 VisA。运行期间的临时热图需要约 6 GB 磁盘空间。`calibration.json` 记录正常图清单和各组统计量。`source/comparison.json` 和 `mvtec/comparison.json` 记录复现核对、三组宏平均、逐类差值、约 1% 和 4% FPR 下的区域统计。MVTec 报告的 `meets_target_criteria` 给出 B、C 各自是否达到双升及定位指标要求。

## 23. 在 `12+18` 完整模型上训练 SAF

第 22 节的 C 组在 MVTec 上提高了像素 AUROC、AP 和 PRO，图像 AUROC 由 92.6544% 降至 92.4388%，约 1% FPR 下的小缺陷检出由 551/815 降至 506/815。本轮从 A 初始化一个新候选 D。CLIP、SCA、DINOv3、局部证据头、关系头、`12+18` 定位头和图传播邻接均冻结，训练与评估共用第 22 节的融合公式。

- **图像监督**使用包含冻结局部与关系分数的完整图像分数。对同类正常／异常对，用 `softplus(0.25 − 分差)` 训练排序。若 A 的异常分数领先至少 0.25，再以 0.50 的权重惩罚 D 的分差低于 A 分差一半的部分。每个 epoch 开始时使用当时的 VisA 正常图校准统计训练，结束后刷新统计。
- **像素监督**保留各层 Focal 和 Dice。原 `0.50` 的原型间隔损失权重平分给原生 patch 间隔和最终热图的区域排序。对每个面积小于图像 0.5% 的八连通域，取其中第 `ceil(0.25 × 区域面积)` 高的分数。该分数需比成对正常图与异常图背景上最高 1% 像素的均值至少高 0.50。背景按步长 4 抽样，并由区域排序损失共同优化。

A 使用归档的 96 张 VisA 正常图统计进行复现检查。C 和 D 使用同一份清单中属于非留出类的 72 张正常图重新校准，以比较两个训练目标。D 的训练配对、随机种子、优化器和预算沿用 C 的记录。默认执行 3 个 epoch，每个 epoch 150 个更新，每次 2 对，学习率 `1e-4`。留出的 `capsules`、`macaroni2`、`pcb2` 用于验证。D 在留类验证上要求两类 AUROC、像素 AP、PRO 和约 1% FPR 小缺陷召回至少达到 A，且至少一项 AUROC 严格提升，才进入固定清单的 MVTec 评估。MVTec 要求两类 AUROC 都严格超过 A，并保住像素 AP、PRO 和小缺陷召回。

### GPU 运行命令

在保存第 21、22 节权重的 GPU 仓库运行。`$VIS` 和 `$TARGET` 分别指向 VisA 和 MVTec。

```bash
git pull --ff-only
python -m zero_shot.saf_full_model_finetune \
  --checkpoint experiment/train_visa_split_stage3_6/final_model.pth \
  --source_root "$VIS" --target_root "$TARGET" \
  --out experiment/zs_saf_full_model_finetune
```

加 `--source_only` 可先单独完成 VisA。`source/full_model_saf.pth` 是 D 的权重，`source/training.json` 记录预算、各项损失与每轮校准，`source/selection.json` 记录进入目标域评估的判据。若 D 通过 VisA 留类选型，`mvtec/comparison.json` 将给出 `D_minus_A`、`D_minus_C` 和 `meets_target_criteria.full_model_saf`。匹配同一输入签名的重跑会复用权重与已有结果。

## 24. 同类难图像对采样

D 的 VisA 像素 AP 从 46.7031% 提升到 51.8517%，图像 AUROC 从 99.8333% 降到 98.4167%。逐图回算发现 D 新增的 18 对正常／异常逆序来自 `pcb2` 的一张低分异常图和 `macaroni2` 的一张高分正常图。其中 16 对原先在 A 中的分差达到 0.25。E 延续 D 的 450 次更新预算、损失和融合公式，从 A 初始化，只改图像排序损失收到的配对。

1. 每个 epoch 开始时，从每个 VisA 训练类分别抽样最多 24 张正常图和 24 张异常图。使用 A 和当时的 E 对这些图计算完整融合分数。候选只来自 VisA 训练划分的非留出类别。
2. 每类把图像对按 E 的异常减正常分差从小到大排列。有两组候选，一组是 A 分差至少 0.25、E 分差已经小于或等于零的对，另一组是在其余组合中分差最小的对。两组各最多保留 8 对。如果两组都有候选，以相同概率选组，再在组内等概率选对。
3. 每次更新保留 D 的两对随机图及其像素监督。图像排序和分差保护损失使用第一对随机图，以及从第二对所属类别选出的一对难图。选中的难图用当前 SAF 重新前向，训练分数沿用该轮 VisA 校准。采样使用独立随机数流，因此像素训练的随机配对序列与 D 一致。

A、D、E 在相同 VisA 留类上比较。A 用归档校准，D 和 E 用相同的 72 张 VisA 非留出类正常图校准。E 通过第 23 节的源域门槛后，A、D、E 才一起进入固定清单的 MVTec 评估。已保存的 D 权重用作等预算对照。

### GPU 运行命令

在之前运行 D 的仓库中使用相同数据和权重路径。若 D 的结果在其他目录，传入 `--full_model_run` 指向其运行目录。

```bash
git pull --ff-only
python -m zero_shot.saf_full_model_finetune --hard_image_pairs \
  --checkpoint experiment/train_visa_split_stage3_6/final_model.pth \
  --source_root "$VIS" --target_root "$TARGET" \
  --out experiment/zs_saf_hard_image_pairs
```

`source/training.json` 记录各类候选图数量、每轮发现的逆序对数量和两类难对的实际抽样次数。`source/comparison.json` 报告 `E_minus_A` 和 `E_minus_D`，`source/selection.json` 记录是否进入 MVTec。目标域双升结果见 `mvtec/comparison.json` 的 `meets_target_criteria.hard_image_saf`。

### A、D、E 固定权重的 MVTec 探索性复测

单独运行一次固定配置的跨域评估，比较保存的 A、D、E 权重。VisA 原选型仍保留 A。入口核对权重哈希、冻结头、VisA 选型与校准记录，以及归档的 MVTec 清单。三组直接使用 VisA 归档的各自校准值。MVTec 仅参与推理和指标计算。

在保存第 23、24 节权重的 GPU 仓库运行，将 `$TARGET` 指向 MVTec。

```bash
git pull --ff-only
python -m zero_shot.saf_hard_image_target_diagnostic \
  --checkpoint experiment/train_visa_split_stage3_6/final_model.pth \
  --target_root "$TARGET"
```

默认读取 `experiment/zs_saf_full_model_finetune/source/full_model_saf.pth` 和 `experiment/zs_saf_hard_image_pairs/source/hard_image_saf.pth`。如训练输出目录不同，分别用 `--full_model_run` 和 `--hard_run` 指定。运行期间的临时热图需要约 6 GB 磁盘空间。

结果写入 `experiment/zs_saf_hard_image_pairs/mvtec_exploratory/`，报告标记 `exploratory: true`，记录 A 的复现检查、`E_minus_A`、`E_minus_D` 和 `meets_target_criteria.hard_image_saf`。通过线与第 22 节一致。相同输入签名的重跑复用已有结果。

## 25. 共享投影的局部与结构双输出头

F 将 A 的局部证据头和结构定位头合到一个模块。DINOv3 第 12、18 层各做一次归一化和 `1×1` 投影。投影初始化由 A 的局部与结构通道拼接。局部读出和结构读出起初各自选择 A 对应的通道，之后两路都可学习利用全部共享通道。首个训练批次会在数值容差内核对两路初始 logits，并记录与 A 的最大绝对误差。

局部输出仍产生 Top 1% 图像证据和有符号像素残差。结构输出仍用局部特征、与图内均值的差和卷积预测结构热图，只将其正向残差加到像素结果。A 与 F 共用同一次 VisualAD 前向得到的 `Z0`、冻结的 `4×4` 关系分数、A1 图传播、A 的校准尺度与融合权重。对比固定在 `12+18` 层。

只训练共享头。从既有 VisA 源域训练清单采样，沿用先前分支训练的 9 个类别。默认 3 轮，每轮 150 次更新，每次 2 个同类正常／异常对。真实掩码约束两路热图，既有结构编辑的掩码监督结构输出，最终像素热图接收小缺陷覆盖损失。完整图像分数使用同类排序和 A 的分差保护。对轻度亮度、对比度增强的正常图和掩码外区域，约束两路响应与 A 在原图同位置的响应一致。

### GPU 运行命令

在保存 A 的 VisualAD、关系头和结构定位权重的仓库运行。`$VIS` 和 `$TARGET` 分别指向 VisA 和 MVTec。

```bash
git pull --ff-only
python -m zero_shot.shared_evidence_study \
  --checkpoint experiment/train_visa_split_stage3_6/final_model.pth \
  --source_root "$VIS" --target_root "$TARGET" \
  --out experiment/zs_shared_evidence_12_18
```

训练完直接评估固定 MVTec 清单。`source/training.json` 保存初始化核对和训练损失，`source/shared_head.pth` 保存 F 的共享头权重。`mvtec/comparison.json` 给出 A 的复现检查、`F_minus_A` 和 `meets_target_criteria.shared_head`。验收要求同时提高图像和像素 AUROC，且像素 AP、PRO 与约 1% FPR 小缺陷召回至少达到 A。

## 26. 在 F 上分别补充第 6 层和第 24 层

以第 25 节已经通过 MVTec 双升验收的 F 为固定基线。冻结 F 的 `12+18` 共享头与原有完整模型，两个候选各训练一个零初始化、无偏置的 `1×1` 投影。在同一次实验中保留两份独立的权重与输出。

| 候选 | 额外输入的位置 | 训练监督 |
| --- | --- | --- |
| F+6 | 第 6 层特征归一化、投影后加到局部读出前的共享特征。结构图仍用 F | 真实掩码、完整图像排序与 F 分差保护、最终热图的小缺陷覆盖及正常背景一致性 |
| F+24 | 第 24 层特征归一化、投影后加到结构上下文计算之前。局部图和图像分数复用 F | 真实掩码、结构编辑掩码、最终热图的小缺陷覆盖及正常背景一致性 |

两个投影共享 F 的 VisA 源域训练清单、训练配对、校准尺度和融合权重。每个投影执行 450 次更新，训练后直接评估固定 MVTec 清单。F+6 的图像和像素 AUROC 均须超过 F。F+24 的图像分数须逐图与 F 一致，像素 AUROC 须超过 F。两组均要求像素 AP、PRO 与约 1% FPR 小缺陷检出至少达到 F。

### GPU 运行命令

在保留 F 权重的仓库执行。`--f_run` 默认指向 `experiment/zs_shared_evidence_12_18`，包括已训练的 `source/shared_head.pth` 和已归档的 `mvtec/results.json`。

```bash
git pull --ff-only
python -m zero_shot.shared_layer_study \
  --checkpoint experiment/train_visa_split_stage3_6/final_model.pth \
  --source_root "$VIS" --target_root "$TARGET" \
  --out experiment/zs_shared_evidence_layers
```

`source/training.json` 保存两组训练损失和初始化检查，`source/layer_additions.pth` 保存新增投影。`mvtec/comparison.json` 中的 `baseline_reproduction` 核对 F 的归档结果，`delta_pp_vs_f` 和 `meets_target_criteria_vs_f` 给出两组相对 F 的差值与验收结果。逐图 `mvtec/results.json` 里的 `frozen` 指该实验的 F 基线。三组热图的临时磁盘空间约 6 GB。

## 27. 用局部与结构证据训练图像关系分支

F 在固定 MVTec 清单上取得图像 AUROC 92.8561%、像素 AUROC 92.2593% 和像素 AP 49.1526%。G 在 F 的 `4×4` 关系头中加入区域证据，让关系分支能判断高响应的位置以及局部、结构和 VisualAD 证据是否出现在同一区域。

每个区域包含三个数值。局部峰值用 VisA 图像级局部证据的校准尺度标准化。结构覆盖率统计该区域内结构 logit 高于 VisA 归档结构均值的比例。VisualAD 峰值取自图传播前的原始 `Z0`，用归档的 `Z0` 校准尺度标准化。三个数值经过无偏置的 `3→64` 线性投影，逐区域加到对应的 DINOv3 关系 token，再经过 F 已有的位置编码、Transformer 和图像读出。

```text
DINOv3 最后一层 → 4×4 池化 → 16 个关系 token ──────────────────┐
F 局部图、F 结构图、原始 Z0 → 4×4 区域证据 → 零初始化投影 ──────┤
                                    逐区域相加 → 冻结关系头 → Q_G
完整图像分数 = 标准化 Z0 + 0.25 × 标准化 P_F + 0.25 × 标准化 Q_G
```

只更新新增投影的 192 个权重。首批用单图推理验证 G 的初始分数复现 F。VisA 使用 F 归档的 9 个源域训练类别，每轮从每类的正常组和异常组各抽至多 24 张。每步抽一个同类随机对和一个同类难对。难对从 F 得分最高的 8 张正常图和最低的 8 张异常图中抽取。完整图像分数接受正常／异常排序监督，对 F 已分开的样本对保留至少一半分差作为软约束。学习率为 `1e-4`，共 3 轮、每轮 150 步。像素热图使用 F 的 `12+18` 共享头、A1 图传播和原有融合。

### GPU 运行命令

使用保存了 F 权重的仓库。默认 `--f_run` 是 `experiment/zs_shared_evidence_12_18`，其中应有 `source/shared_head.pth`、`source/training.json` 和归档的 `mvtec/results.json`。`$VIS` 和 `$TARGET` 分别指向 VisA 和 MVTec。

```bash
git pull --ff-only
python -m zero_shot.region_relation_study \
  --checkpoint experiment/train_visa_split_stage3_6/final_model.pth \
  --source_root "$VIS" --target_root "$TARGET" \
  --out experiment/zs_region_relation
```

训练结束后直接评估固定 MVTec 清单。新增权重和训练记录写入 `source/region_relation.pth` 和 `source/training.json`。逐图结果中的 `frozen` 表示 F，`region_relation` 表示 G。`mvtec/comparison.json` 记录 F 归档复现情况、逐类像素热图的 SHA-256、图像 AUROC、AP、F1 及差值。通过条件为 F 复现成功、G 的图像 AUROC 严格高于 F，且 15 类像素热图逐类完全一致。约 1% 和 4% 背景误报率下的缺陷检出也在同一份报告中。

## 28. 在 MPDD 和 BTAD 上评估冻结的 G

直接加载 VisA 上训练完成的 G。推理使用 G 的区域证据投影、共享局部／结构头、已固定的 VisA 校准统计量和融合权重。每个目标域只读取 `meta.json` 的 `test`，使用图像标签与异常掩码计算指标。

在保留第 25、27 节权重和数据的 GPU 机器运行。脚本默认依次评估 MPDD 和 BTAD，可按机器实际路径覆盖 `PYTHON_BIN`、`DATA_ROOT` 和 `VISUALAD_CKPT`。

```bash
git pull --ff-only
bash experiment/run_zs_region_relation_transfer.sh
```

指定其他数据集时，在脚本后传入数据目录名。数据集需要包含测试图像、图像标签和异常掩码。也可以直接运行 `python -m zero_shot.region_relation_transfer --help` 查看自备 `eval` 清单的入口。脚本校验并加载原 VisualAD 权重、结构与关系头权重、`source/shared_head.pth` 和 `source/region_relation.pth`。运行前需在 GPU 机器保留这些权重。

每组输出到 `experiment/zs_region_relation_transfer/<dataset>/`。其中 `target_manifest.json` 固定测试清单，`results.json` 保留 G 的逐图分数，`summary.json` 给出每类样本量、图像 AUROC／AP／F1、像素 AUROC／AP／F1／PRO 和按类别宏平均。

## 29. 冻结 G 的工业结果与医学跨域评估

本轮新增的三份结果使用与 MPDD、BTAD 相同的 G 权重。数值为按类别宏平均的百分比。

| 目标域 | 测试图像 | 图像 AUROC | 图像 AP | 像素 AUROC | 像素 AP | 像素 AUPRO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DAGM | 4,200 | 99.85 | 99.87 | 97.93 | 70.67 | 96.05 |
| DTD | 1,304 | 98.45 | 99.50 | 98.64 | 73.44 | 96.39 |
| SDD | 340 | 89.10 | 54.29 | 98.61 | 19.32 | 95.69 |

DAGM 和 DTD 的图像指标与像素指标均较高。SDD 在 54 张异常图上评估，像素 AUROC 和 AUPRO 较高，但像素 AP 仅 19.32%。这说明像素排序的整体区分度与高分像素的精确率需要一起看。每个目标域目前只有 G 的结果，若要估计模块收益，需要在同一清单上做成对对照。

医学首轮使用 [BMAD 官方发布](https://github.com/DorisBao/BMAD#our-datasets)的脑 MRI（Brain）、肝脏 CT（Liver）和视网膜 OCT（Retina_RESC）。复用工业测试的 G 权重和 VisA 校准，只读取各模态官方测试划分。MRI 和 CT 的图像指标以二维切片为单位。原始 VisA、医学训练集和验证集均无需参与这次运行。

把下载并解压的三个模态目录放到同一个 `BMAD_ROOT` 下。若实际目录名不同，可将实际目录名作为参数传入。沿用已有权重的 GPU 环境运行。

```bash
git pull --ff-only
BMAD_ROOT=/path/to/BMAD bash experiment/run_zs_bmad_transfer.sh
# 先评估一个模态时，例如 Brain
BMAD_ROOT=/path/to/BMAD bash experiment/run_zs_bmad_transfer.sh Brain
```

运行前生成 `bmad_test.json`，按文件名配对并检查异常掩码。图像分数沿用原输入分辨率。全量医学测试的像素指标默认在 `128×128` 网格上计算，以降低大量切片一起排序的内存占用。热图使用区域平均，二值掩码使用最大池化。输出记录网格大小。若使用 `BMAD_PIXEL_SIZE` 改变网格，另设 `BMAD_RUN` 保存结果。不同网格的像素指标应分开报告。

结果输出到 `experiment/zs_region_relation_bmad/<模态>/`。`summary.json` 记录图像 AUROC、AP、F1 与像素 AUROC、AP、F1、VisualAD AUPRO。汇总时以相同测试划分、网格和指标定义进行对比。

## 30. MVTec AD → VisA 反向跨域验证

从通用 CLIP 和 DINOv3 权重开始，在 MVTec 上重训 VisualAD 两阶段底座、局部证据头、4×4 结构关系头、12/18 层结构定位头、共享投影 F 和区域关系投影 G。原有传播参数、融合权重和训练预算沿用正向配置。MVTec 官方训练正常图与按类别和异常标签分层抽取的 80% 官方测试图构成源域训练集，其余 20% 用于源域验证，划分种子为 42。底座和初始局部证据头使用全部源域训练类别。关系头、结构头、F 和 G 的训练留出 `bottle`、`grid`、`transistor`，使用这三类的源域验证样本记录关系头对照。反向实验预先固定 G 的 4×4 结构关系配置，源域对照结果单独归档。

所有分数校准均来自 MVTec。最终在 [VisA 官方 `1cls.csv` 测试划分](https://github.com/amazon-science/spot-diff/blob/main/split_csv/1cls.csv)上逐图比较同底座 VisualAD（原始 Z0 与 Top 1%）、F 和 G。三组共享测试清单、输入分辨率和指标口径。报告包括每类及宏平均的图像 AUROC、AP、F1，像素 AUROC、AP、F1 和 VisualAD AUPRO，以及 `F−VisualAD`、`G−F`、`G−VisualAD` 的百分点差。程序校验 F 与 G 的像素热图哈希一致。

在已有 VisualAD GPU 环境的机器运行。`MVTEC_ROOT` 下需要 `meta.json`，`VISA_ROOT` 下需要官方测试图片、掩码和 `split_csv/1cls.csv`。可用 `PYTHON_BIN` 覆盖 Python 路径，用 `--visa_csv` 指定 CSV 的实际位置。

```bash
git pull --ff-only
MVTEC_ROOT=/path/to/mvtec VISA_ROOT=/path/to/visa bash experiment/run_zs_mvtec_to_visa.sh
```

带 `--prepare_only` 可先核对数据并固定清单。默认输出在 `experiment/zs_mvtec_to_visa/`。每个完成的训练阶段记录输入与权重哈希，再次运行复用通过核验的阶段。实验汇总在 `visa/comparison.json`，逐图和逐类结果在 `visa/results.json`，训练来源在 `source/summary.json` 和各阶段的 `receipt.json`。

## 31. 第三阶段联合训练对照

**VisA 作为测试集时使用 MVTec 训练。MVTec、其他工业集和医学集作为测试集时使用 VisA 训练。** 前两阶段加载对应源域的 VisualAD 检查点，第三阶段直接初始化共享局部／结构头、4×4 关系头和零初始化的区域投影。每轮 300 步，每步两个同类正常／异常对。固定在源域预热 2 轮，再联合训练 4 轮。同一来源的目标数据集复用这一次训练的结果。

预热使用真实掩码、结构编辑掩码和关系排序损失。预热后用每个训练类预留的 8 张正常图计算分数尺度，并固定到训练完成和目标域评估。联合训练继续使用上述监督，并加入 F 的图像排序、小缺陷覆盖和背景一致性，以及 G 的图像排序和 F 分差保护。G 损失对局部、结构和 VisualAD 证据停止梯度，使用一份同步的冻结关系读出计算得分。首个联合训练批次检查 G 的损失只对区域投影产生梯度。A1 图传播沿用固定参数。

在保存原 VisualAD 源域权重的 GPU 机器上运行。程序核对源域检查点、训练清单、目标域测试清单和归档结果的来源。各数据集沿用原测试划分和指标，医学图像级与像素级按已有标注分别评估。

```bash
git pull --ff-only
TARGET_DATASET=visa bash experiment/run_zs_joint_stage3.sh --variant v1   # MVTec → VisA
TARGET_DATASET=mvtec bash experiment/run_zs_joint_stage3.sh --variant v1  # VisA → MVTec
TARGET_DATASET=btad bash experiment/run_zs_joint_stage3.sh --variant v1   # 复用上一行的 VisA 联合权重
```

目标目录还可选 `mpdd`、`dagm`、`dtd`、`sdd`、`brain_mri`、`headct`、`OCT17`、`clinicdb`、`endo` 和 `Kvasir`。可设 `MVTEC_ROOT`、`VISA_ROOT`、`TARGET_ROOT`、`REVERSE_RUN` 和 `JOINT_RUN` 覆盖路径，以 `--checkpoint` 指定同一份源域权重的其他位置。`--prepare_only` 仅运行输入检查。默认输出按来源分到 `experiment/zs_joint_stage3/mvtec_source/` 和 `experiment/zs_joint_stage3/visa_source/`。`source/receipt.json` 记录每轮损失与校准，`<目标集>/comparison.json` 比较联合版 F/G 与归档结果。在含像素指标的测试中校验联合版 F/G 像素热图完全一致。

## 32. 训练后校准对照与渐进式联合训练 V2

沿用第 31 节的跨域划分和推理结构。只在测试 VisA 时用 MVTec 训练，其他目标集共用 VisA 模型。图传播、热图融合和图像评分公式保持固定。两组均只用源域训练划分中预留的正常图校准，VisA 为 72 张，MVTec 为 96 张。目标集标签只用于评估。

1. **recalibrated** 从 `experiment/zs_joint_stage3/<源域>_source/source/joint_stage3.pth` 加载 V1，检查权重哈希和预留正常图路径，冻结所有参数，重算最终模型的 Z0、局部峰值、局部像素、关系分数与结构像素统计量。与 V1 比较可单独观察重新校准的影响。
2. **v2** 复用前两阶段 VisualAD 权重，重新初始化第三阶段。每个源域使用一个 AdamW 和一个训练循环，6 轮 × 300 步。第 2 轮结束时校准供训练使用，全部训练结束再校准供推理使用。V2 单独运行只需源域 VisualAD 权重、DINOv3 等基础权重、数据及仓库中的 V1 结果记录，无需 V1 任务头权重。

| 轮次 | 训练内容 | 共享头与关系头学习率 | G 投影学习率 |
|---|---|---:|---:|
| 1–2 | 真实掩码、结构编辑、局部与关系排序 | 3e-4 | 不更新 |
| 3 | 增加 F 图像排序、分差保护、小缺陷覆盖和全批次背景一致性 | 3e-4 | 不更新 |
| 4 | 加入 G 随机对与困难对排序、分差保护 | 3e-4 | 1e-4 |
| 5–6 | 继续联合训练，降低基础头学习率 | 1e-4 | 1e-4 |

局部头以源域正常图 Z0 的第 99 百分位为阈值，对主干漏检和误检像素的 Focal 项赋 3 倍权重，Dice 项保持原权重。局部 Top 1% 排序损失权重为 0.5。结构头继续使用真实掩码与局部编辑掩码。第 3 轮起，每轮开始时冻结共享头副本，为每步两对样本的全部四张图提供背景一致性参考。

第 4 轮起，每轮开始时固定当轮关系头副本。每类正常图与异常图各抽最多 24 张，以当轮 F 分数排序。G 每步使用一对随机样本和一对困难样本，后者来自同类最高分的 8 张正常图与最低分的 8 张异常图。每轮重建源域证据池，G 损失只更新 192 个投影参数。此池只在训练期间存在。优化步数固定，额外的前向计算会增加耗时。

### 在 GPU 机器运行

```bash
git pull --ff-only
STUDIES="recalibrated v2" bash experiment/run_zs_joint_stage3_v2.sh
```

上述命令先执行重新校准对照，再执行 V2，每组覆盖 13 个数据集。任一任务失败就停止，修复后重跑原命令会复用已经校验通过的阶段。可按需缩小范围。

```bash
# 仅检查输入、归档与所需权重
bash experiment/run_zs_joint_stage3_v2.sh --prepare_only
# 仅运行 V2，先看两个跨域方向和纹理、医学数据集
STUDIES=v2 TARGETS="mvtec visa dagm dtd btad brain_mri headct" bash experiment/run_zs_joint_stage3_v2.sh
# 仅做 V1 最终权重校准对照
STUDIES=recalibrated bash experiment/run_zs_joint_stage3_v2.sh
```

`V1_ROOT` 默认指向 `experiment/zs_joint_stage3`，`STUDY_ROOT` 默认指向 `experiment`。其余 GPU 和数据路径沿用第 31 节。输出分别在 `zs_joint_stage3_recalibrated` 和 `zs_joint_stage3_v2` 下，按源域分目录。`source/receipt.json` 中的 `before_recalibration` 和最终统计量可用于检查尺度变化。目标目录的 `comparison.json` 中，`G` 代表原分步训练，`G_v1` 代表第 31 节联合训练，`G_joint` 代表当前实验。各差值单位为百分点。用同一目标集的 V2 和重新校准组比较，可观察统一采用训练后校准时整个训练方案的影响。V2 同时改变多项监督，无法仅凭此比较归因于某一项损失。

## 33. V2 固定权重的校准与区域证据注入对照

在第 32 节的 GPU 机器运行。沿用最终 V2 权重，读取源域训练记录中第 2 轮结束时的 `before_recalibration`，同时切换局部、结构、关系和 Z0 统计量。只补测 A/B，C/D 直接读取原始 V2 评估结果。程序不会创建优化器、重训或覆盖 V2 权重。若缺少原始权重或校验不一致，则停止。

| 组别 | 校准统计 | 区域证据注入 |
|---|---|---|
| A | 第 2 轮 | 关闭，保留关系头 |
| B | 第 2 轮 | 开启 |
| C | 第 6 轮 | 关闭，保留关系头 |
| D | 第 6 轮 | 开启 |

```bash
git pull --ff-only
STUDIES=v2_warmup bash experiment/run_zs_joint_stage3_v2.sh
```

默认评估 13 个跨域目标集。只测部分目标可加环境变量 `TARGETS="mvtec visa dagm brain_mri"`。可用 `V2_ROOT` 指定含两个源域子目录的 V2 归档根目录。输出位于 `experiment/zs_joint_stage3_v2_warmup/`。完整运行写入 `summary.json`，部分运行写入 `summary_subset.json`。汇总中的 `macro` 按有对应指标的数据集等权平均，单位为百分数，`datasets` 保留 0–1 原始分数以及百分点差。每个目标的 `comparison.json` 中 `calibration_study` 还提供逐类结果。

A−C 和 B−D 衡量恢复预热统计的影响，B−A 和 D−C 衡量两种校准下 G 的增益。前两项可同时考察图像级与像素级，后两项的像素差应为零。四组共享同一源域最终训练权重，不用目标域样本校准，也不按目标集单独选取最优组。

## 34. V2-F 独立校准对照与 V3 任务适配

图像评分和像素热图共用第 6 轮结束后的权重。分别按下表取源域正常图统计量，对每项响应做 `(x - mean) / std`。统计量来自同一批预留正常图，训练期间不使用目标域数据。

| 输出 | 使用的统计量 | 统计时点 |
|---|---|---|
| 图像分数 | Z0、局部 Top 1% 分数、区域关系分数 | 第 2 轮结束 |
| 像素热图 | 局部像素响应、结构像素响应 | 第 6 轮结束 |

两组均保留 4×4 关系头，关闭额外的 G 区域注入。V2-F 对照加载原始 V2 最终权重，仅在内存中替换图像统计量。逐图核对第 33 节 A 的分数，绝对误差上限为 1e-5，并核对 C 的热图哈希。无掩码或单标签数据集只检查可用任务。对照组不训练。

V3 复用源域 VisualAD 和冻结的 DINOv3，从头训练第三阶段。第 12、18 层共用原有投影结构，局部分支取每层特征与 3×3 邻域均值之差，两层共用一个局部适配器。结构分支先平均两层特征，再经膨胀率为 2 的适配器学习空间上下文。两个适配器各用 1×1 降维、3×3 逐通道卷积、1×1 升维，瓶颈宽度 16，末层零初始化，输出以残差方式加入。首批检查初始输出一致性与梯度。保留 V2 的局部排序、困难像素监督、结构编辑、关系排序、F 排序和像素约束。省去 G 投影、G 损失和对应采样池。每源域一个 AdamW、6 轮 × 300 步，第 5 轮起学习率降至 1e-4。V3 使用自己各轮的统计量，最终检查点直接保存部署所需的混合统计量。

```bash
git pull --ff-only
bash experiment/run_zs_joint_stage3_v3.sh
```

默认先验证 V2-F，再运行 V3。测试 VisA 使用 MVTec 训练，其他 12 个目标均使用 VisA 训练。仅执行一组可设 `STUDIES=v2_dual` 或 `STUDIES=v3`，指定目标集可设 `TARGETS="mvtec visa dagm btad"`。只检查输入可追加 `--prepare_only`。默认读取第 32、33 节归档，路径可通过 `V2_ROOT`、`WARMUP_ROOT` 指定。V2-F 重放还需原 V2 第三阶段权重。V3 可单独训练，比较时仍会读取 A、C 的归档输出。

结果在 `experiment/zs_joint_stage3_v2_dual` 与 `experiment/zs_joint_stage3_v3` 中。完整汇总为 `summary.json`，部分目标为 `summary_subset.json`。每个目标的 `comparison.json` 同时给出相对第 33 节 A 图像指标与 C 像素指标组合及原分步 G 的百分点差。所有目标共用同一规则。校准时点依据已有目标集结果提出，因此这些对照属于探索性实验，后续应在未参与方案选择的新目标上验证。

## 35. 局部适配器对图像评分的影响与 V4 分流训练

先在保留 V3 权重的 GPU 机器运行以下命令。默认只做推理对照，两个源域各重算一次统计量，零次参数更新。

```bash
git pull --ff-only
bash experiment/run_zs_joint_stage3_v4.sh
```

同一次前向计算保留适配后的局部图和结构图，图像评分改用适配前的共享投影与原局部读出。三个分数使用同一套 V3 权重。

| 汇总列 | 图像局部峰值 | 局部峰值标准化 |
|---|---|---|
| V3 | 适配后 | 原第 2 轮 |
| bypass_fixed_scale | 适配前 | 原第 2 轮 |
| measured_F | 适配前 | 最终权重在相同源域预留正常图上重算 |

仅替换局部 Top 1% 的均值和标准差。Z0、关系分数和两个像素分支仍用 V3 原参数。有掩码的数据集逐类校验热图哈希，任何不一致都报错。图像指标中 `bypass_only` 表示固定原尺度时绕过适配器的变化，`patch_recalibration_only` 表示随后校准的额外变化，`vs_V3` 是两者的合计，单位均为百分点。仅像素标注的目标用于热图回归检查。

若需要验证训练时分流，单独运行下列命令。V4 沿用第 34 节的双校准和每源域 1800 步预算，局部排序和 F 图像排序、分差保护均使用适配前的局部输出。像素掩码、小缺陷覆盖和背景一致性继续使用适配后输出。共享投影与局部读出仍同时接收两个任务的梯度。首个联合批次检查图像排序损失不会向两个适配器传递梯度。V4 的像素热图允许变化。

```bash
STUDIES=v4 bash experiment/run_zs_joint_stage3_v4.sh
```

默认覆盖 13 个目标，只有测试 VisA 时使用 MVTec 训练。可设 `TARGETS="mvtec visa mpdd btad"` 进行小范围验证。可设 `V3_ROOT` 指向第 34 节的 V3 结果与权重根目录。两组分别写入 `experiment/zs_joint_stage3_v3_bypass` 和 `experiment/zs_joint_stage3_v4`，完整汇总为 `summary.json`，部分汇总为 `summary_subset.json`。同一数据集的 `comparison.json` 也保留相对 V2-F 和分步 G 的差值。预先固定全局方案，不对每个目标单独选择评分路径。

## 36. V5 实验 · 冻结的图像条件锚点监督 DINOv3 共享特征

默认模型仍为 V2-F。V5 待 GPU 验证。研究问题是同一幅图的正常和异常视觉锚点，能否让共享特征同时改善图像排序和缺陷定位。与之前的 SAF 原型间隔实验不同，本次不更新 SAF。相关工作 [CoMAS](https://arxiv.org/abs/2612.05319) 让两个分支共同更新文本锚点。本实验冻结已有视觉锚点，检验训练期辅助监督的作用。

沿用前两阶段权重，第三阶段每个源域训练 6 × 300 步，前 2 轮沿用 V2 热身。第 3 至 6 轮复用计算 Z0 的 CLIP 前向结果。第 12、18 层各用一个无偏置线性层，将该层的正常与异常 SCA 锚点映射到同一 DINO 共享投影空间。每个位置计算 d = cos(P, A异常) − cos(P, A正常)。以面积插值得到缺陷占比 q，分别按 q 和 1−q 对 max(0, 0.2−d) 和 max(0, 0.2+d) 求加权平均，再对有效类别和两层取均值。总损失增加 0.1 倍该项。辅助梯度只进入临时投影和 DINO 共享投影。源域真实掩码提供监督，目标域不参与训练或校准。

保留历史 V2 训练时独立的 G 投影及其采样日程。导出时只保留 F 和双校准统计，图像用本次第 2 轮统计，像素用第 6 轮统计。推理不增加参数。只有测试 VisA 时用 MVTec 训练，其余 12 个目标复用 VisA 训练的权重。

| 组别 | 第三阶段的附加监督 | 目的 |
|---|---|---|
| V2-F | 无 | 已归档基线 |
| v5 | 同图 SCA 锚点 | 主实验 |
| v5_proto | 每层一对可学习的通用向量 | 检查单纯增加间隔监督的效果，参数量不同 |
| v5_shuffle | 同批次随机错配整对锚点，原索引不保留 | 保持参数量一致，检验图像对应关系 |

在原 GPU 环境中先运行主实验。正式运行前会自动检查微小缺陷梯度、两层索引和冻结边界。准备模式只检查清单、数据路径和历史记录。

```bash
bash experiment/run_zs_joint_stage3_v5.sh --prepare_only
bash experiment/run_zs_joint_stage3_v5.sh
# 主实验有收益后再运行对照
STUDIES="v5_proto v5_shuffle" bash experiment/run_zs_joint_stage3_v5.sh
```

结果分别写入 `experiment/zs_joint_stage3_<组别>/`。检查源域 receipt 中第 3 至 6 轮的 anchor_margin，以及各目标 comparison.json 的 vs_V2_F_dual。完整 summary.json 按指标分别汇总 10 个适用数据集。预设目标为图像和像素 AUROC 宏均值同时超过 V2-F，像素 AP 和 AUPRO 不下降，同时报告 MVTec、VisA、MPDD 及医学各集变化。若错配组与主实验相近，不能将收益归因于同图条件信息。既有目标已用于研发比较，独立泛化结论需要新目标验证。

## 37. V6 · 检测与定位的梯度诊断、通道解耦和区域监督

V5 在 10 个适用数据集上的图像 AUROC 比 V2-F 低 0.0083 个百分点，像素 AUROC 高 0.0034 个百分点。单次训练不足以判断是否存在梯度冲突。V6 从原 V2 训练配置重新开始，保留 G 独立训练、F 双校准推理和原评分公式，关闭 V3/V4 适配器及 V5 锚点损失。默认模型仍为 V2-F。

| 组别 | 私有通道 | 区域监督 | 用途 |
|---|---|---|---|
| v6_a | 关 | 关 | 重训对照，测量共享投影梯度 |
| v6_b | 开 | 关 | 测试分开任务通道与读出的效果 |
| v6_c | 关 | 开 | 测试区域位置监督的效果 |
| v6_bc | 开 | 开 | 观察两项改动能否互补 |

### 梯度测量

每轮 300 步，每 10 步采样一次，分别在 DINOv3 第 12、18 层之后的可训练 1×1 投影权重上计算图像和像素损失的梯度。图像侧包含局部排序、F 排序、分差保护和可选的局部区域监督。像素侧包含两种掩码损失、结构编辑、小区域覆盖及背景一致性。各项沿用实际训练权重与启用轮次。独立的关系头损失及 G 损失对这些投影没有梯度。采用 autograd.grad 读出，原训练反传和优化器更新保持不变，暂不执行 PCGrad。

记录非零梯度对数 valid、平均余弦 mean_cosine、负余弦占比 conflict_rate 和两侧平均范数。零范数样本不参与余弦统计。A/C 使用 128 通道，B/BC 仅统计 64 个共享通道，范数不能直接跨维数比较。负余弦只表示当前批次的方向冲突，不能单独证明它导致跨域指标下降。

### 结构和监督

B/BC 从第一轮开始将每层 128 个通道分成共享 64、像素私有 32、图像私有 32。两个局部读出分别读取共享和本任务私有的 96 维。结构预测只读取像素路径，其中残差直连使用第 32 至 95 号通道（从零计数）。图像与像素局部输出初值相同，独立更新。每次诊断验证梯度没有越过私有通道。该组同时改变通道分配与读出，不能仅凭这一组判定哪部分贡献更大。

C/BC 第 3 至 6 轮对源域真实掩码做 4×4 面积池化，并按图归一化。空掩码不贡献区域损失。第 24 层关系头复用原有多头注意力参数，取 Query 对 16 个区域的平均注意力，移除自身后归一化。第 12、18 层的图像局部响应在每个区域内做 LogSumExp，再跨区域做 Softmax。两者各对目标区域分布计算交叉熵，分别乘以 0.05 加入总损失。局部区域损失通过共享通道影响像素分支，关系头注意力损失仅更新关系路径。推理不需要掩码或额外的区域损失计算。区域监督的两个子项在这轮合并测试。

思路参考 [UniADet](https://arxiv.org/abs/2601.05552) 的任务解耦、[AD-DINOv3](https://arxiv.org/abs/2509.14084) 的异常区域引导，以及 [PCGrad](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) 的梯度冲突分析。这里用现有关系 Query 和局部响应实现，保留原冻结主干。

### GPU 运行与结果

```bash
bash experiment/run_zs_joint_stage3_v6.sh --prepare_only
bash experiment/run_zs_joint_stage3_v6.sh
```

准备模式检查文件和历史协议。正式运行先做 CUDA 小张量检查，然后按 A、B、C、BC 顺序执行。仅测试 VisA 时使用 MVTec 源，其余目标使用 VisA 源。每组两个源各 1800 步，完整四组共 14400 步、52 次目标评估。源域训练结果按组缓存。仅运行诊断对照可设 STUDIES=v6_a。缩小范围可设 TARGETS="mvtec visa mpdd"。完整输出位于 experiment/zs_joint_stage3_v6_*/summary.json，子集为 summary_subset.json。

先看 A 与归档 V2-F 的差值，再看 B−A、C−A、BC−A，并检查 BC−B 和 BC−C。summary 的 gradient_stats 包含两源逐轮记录。有匹配的 A 时，datasets 下同时给出 vs_V6_A，macro 只在该指标全部适用目标都有对照时展示 V6_A。重点看图像和像素 AUROC 是否同时超过两份对照，像素 AP 与 AUPRO 是否持平或改善。逐集报告两种 AUROC 的共同提升数量，按工业和医学分别分析。单次运行仅用于筛选，微幅差异需多随机种子复验。

## 38. V7 跨主干局部注意力实验（v7_cross）

保留 V2-F 作为默认版本。V7 只改变第三阶段的中间特征交互，冻结两个主干和 VisualAD 的 SCA、SAF。第 12、18 层分别从同一张输入图像中提取 DINOv3 特征和经过 SAF 的 CLIP Patch。前者经原来的 128 维共享投影产生查询，后者去掉特殊令牌，双线性插值到 32×32 后提供键和值。每层独立使用 4 个注意力头，每头 8 维，查询只访问对应位置周围的 5×5 窗口，softmax 排除网格外的补齐位置。

每个位置的输出为 H' = H + γ Wout softmax(QKᵀ/√8)V。每层独立学习一个标量 γ，初值为 0，初始输出与相同初始化的共享头一致。局部读出和结构读出均使用 H'。第 24 层关系头与图传播、原始 Z0、F 的图像评分和像素融合公式保持不变。沿用 V2 训练时的独立 G 投影，推理只使用 F。不开启 V5 损失、V6 私有通道或区域监督。

使用源域原有前两阶段权重，重新训练第三阶段，每个源域 2 轮预热和 4 轮联合训练，每轮 300 步。图像和像素分别取本次第 2、6 轮源域统计量。真实图像的 Z0 与注意力共用同一次 CLIP 编码，光照增强和结构合成图会增加 CLIP 前向计算。推理也增加注意力参数和计算量。只有 VisA 测试使用 MVTec 源，其他目标复用 VisA 源。目标域逐图推理，不使用目标域样本库。

```bash
bash experiment/run_zs_joint_stage3_v7.sh --prepare_only
bash experiment/run_zs_joint_stage3_v7.sh
```

正式运行先做 CUDA 小张量检查。可用 TARGETS="mvtec visa mpdd" 限定目标，后续完整运行复用相同配置的源域训练和已完成的评估。实验单独写入 experiment/zs_joint_stage3_v7_cross。每个源域 source/receipt.json 中 cross_gamma 按第 12、18 层顺序记录各轮残差系数。检查 summary.json 的 measured_F 与 V2_F_dual，逐目标查看 comparison.json。主目标是两项 AUROC 宏平均同时提升，并检查像素 AP、AUPRO 和七个工业集的双指标改善数量。单次实验不能确定收益来自语义互补还是额外参数，后续可做同参数量对照。
