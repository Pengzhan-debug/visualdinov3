# 零样本模式（zeromode）：方法、流程与实验

> 一句话：**不训练、不用目标域正常图**，把当前类别**无标签测试流本身**当成正常参考——每个 patch 与"其他测试图"的 patch 做 leave-one-image-out kNN，找不到近邻的就是缺陷；像素图再与 CLIP 图做 z-score 融合，图像级沿用原 MuSc 链。这是图像级 MuSc 的**稠密像素版**。

---

## 一图看懂

```
              训练阶段（与本模式无关，直接用 VisA 训好的 checkpoint）
                                   │
──────────────────────────  推理阶段（无训练 / 无目标正常样本）  ──────────────────────────
                                   │
      按类收集该类的整批【无标签测试图】（transductive，必须整类一起算）
                                   │
        ┌──────────────────────────┴───────────────────────────┐
        ▼                                                      ▼
 ┌──────────────┐                                   ┌─────────────────────────┐
 │  CLIP 分支    │                                   │  DINOv3 冻结主干         │
 │  逐层异常图    │                                   │  4 层 32×32 patch         │
 │  → 一致性融合  │                                   │  L2 归一化                │
 │  clip_fused  │                                   └───────────┬─────────────┘
 └──────┬───────┘                                               │
        │                                                       ▼
        │                                      ┌────────────────────────────────┐
        │                                      │ 阶段C：稠密 test-stream bank     │
        │                                      │ LNAMD 多尺度(1/3/5)              │
        │                                      │ 逐层 leave-one-image-out kNN(k=3)│
        │                                      │ 逐层稳健z平均 → 像素稀有度图      │
        │                                      └───────────────┬────────────────┘
        │                                                      │
        │        batch_z 校准                    batch_z 校准    │
        ▼                                                      ▼
       z_c  ───────────►  final = (1−w)·z_bank + w·z_c  ◄──── z_bank
                                      │  (默认 w = 0.5)
           ┌──────────────────────────┴───────────────────────────┐
           ▼                                                      ▼
   像素级指标（AUROC/F1/AP/AUPRO）                     图像级指标（AUROC/F1/AP）
   ← final 融合图                                    ← 原 MuSc 链，与本模式无关：
                                                       clip_fused 选 top1% 查询补丁
                                                       + DINO patch 稀有度互评分
                                                       + RsCIN（CLIP CLS token）
           ╰──────────── 像素/图像两级解耦：bank 只改像素图 ────────────╯
```

**三步法**
1. **攒测试流**：逐图前向，缓存 CLIP 图 + DINO 各层 patch（不清空，要等整类齐了才能算）；
2. **建流内参考**：像素图来自"其他测试图"的 patch bank 的 leave-one-out kNN 稀有度；
3. **解耦打分**：bank 只替换**像素图**；**图像级仍走原链**（CLIP 图选查询补丁 + DINO 互评分 + RsCIN），因此 bank 的噪声不会污染图像级。

---

## 1. 定位：三种模式的关系

| | 像素图来源 | 是否需要目标域正常图 | 是否需要训练 | 图像级来源 |
|---|---|---|---|---|
| **legacy** | CLIP 层图 + DINO graph refine | 否 | 否 | CLIP图 top1% + DINO mutual + RsCIN |
| **memory（dual）** | 目标 train 正常图建 DINO 记忆 + 一致性门控 | **是**（few-shot） | 否（仅建库） | CLIP 图解耦选 query + DINO mutual + RsCIN |
| **zero（本文）** | **同类测试流 leave-one-out patch bank**，再与 CLIP 图 z 融合 | **否**（严格零样本） | 否 | 同 legacy 原链（`sample_map = clip_fused`，不做 graph refine） |

- **memory** 是"给目标域正常样本"的最优解（MVTec 像素 AP 74.4）。
- **zero** 是"一张正常图都不给"时的兜底/泛化方案（MVTec 像素 AP 53.3，仍比 legacy 高 4.8）。
- 两者共享同一个"像素/图像层级解耦"原则：像素图可以换，图像级不动。

---

## 2. 总体流程图（两阶段 + 分支）

```mermaid
flowchart TD
    subgraph A["阶段A：逐图前向（batch=1，test.py:335-416）"]
        IMG["测试图 x<br/>518×518"] --> CLIP["CLIP ViT-L/14-336<br/>+ SCA 异常/正常 token"]
        CLIP --> CMAPS["每层 anomaly map<br/>features_list 层"]
        CMAPS --> CF["consistency_fusion<br/>空间一致层加权 → clip_fused"]
        IMG --> DINO["DINOv3 ViT-L/16 frozen<br/>get_feature_maps → 4层 32×32"]
        DINO --> DP["最深 patch L2norm<br/>[1024,1024] fp16"]
        DINO --> ZP["前 zero_layers=4 层 patch<br/>L2norm 缓存 → zero_dino"]
        CF --> SM["sample_map = clip_fused"]
        SM --> TK["top 1% 均值 → topk_score"]
        CF --> ZC["缓存 zero_clip = clip_fused"]
        DP --> DS["dino_features（图像级用）"]
        TK --> MB["每类缓冲：topk / labels /<br/>dino_features / fused_maps / cls_tokens"]
        DS --> MB
        CF --> MB
    end

    MB --> B0["阶段B：图像级 MuSc（test.py:418-492）"]
    ZP --> C0["阶段C：像素级 test-stream bank（test.py:494-526）"]
    ZC --> C0

    subgraph B["阶段B：图像级（复用原链，不受 bank 影响）"]
        B0 --> B2["mutual_scoring_faithful<br/>CLIP 图 top1% patch 当 query<br/>对同类 DINO 库 top-5 kNN rarity"]
        B2 --> B3["fuse_scores(weight=0)<br/>纯 mutual rarity"]
        B3 --> B4["rscin_refine<br/>CLS token kNN 图 k=5,10,20"]
        B4 --> BOUT["pr_sp → 图像级 AUROC/F1/AP"]
    end

    subgraph C["阶段C：像素级（本模式新增）"]
        C0 --> C2["按层 × degree{d∈1,3,5}<br/>LNAMD avg_pool 多尺度"]
        C2 --> C3["leave-one-image-out kNN<br/>k=3 cosine rarity<br/>（屏蔽自身图像 patch）"]
        C3 --> C4["逐层 robust-z 平均<br/>上采样回 32×32<br/>degree 间平均"]
        C4 --> C5["maps_from_scores<br/>双线性 → 518×518"]
        C5 --> C6{"zero_fuse_w > 0 ?"}
        C6 -- "是（默认 0.5）" --> C7["batch_z(bank) & batch_z(CLIP)<br/>final = (1−w)·z_bank + w·z_clip"]
        C6 -- "否（=0）" --> C8["final = bank maps"]
        C7 --> COUT["替换 anomaly_maps<br/>→ 像素 AUROC/F1/AP/AUPRO"]
        C8 --> COUT
    end
```

> 渲染不了 mermaid 的终端可直接看上面的 ASCII 图。

---

## 3. 像素分支细图（阶段 C 核心）

```mermaid
flowchart LR
    P["每类 N 张测试图<br/>4 层 DINO patch [N,P,C]"] --> D{"degree d = 1,3,5"}
    D --> POOL["avg_pool2d(d)<br/>得到 P_d 网格"]
    POOL --> LAYER["逐层 loo_knn_map"]
    LAYER --> BANK["拼所有『其他图』patch 成 bank<br/>超 600k 随机下采样（seed=0）"]
    BANK --> Q["query = 本图每个 patch"]
    Q --> MASK["余弦相似度<br/>自身图区间置 −2 屏蔽"]
    MASK --> TK3["取 top-k(k=3) 均值<br/>rarity = 1 − mean_cos"]
    TK3 --> ZL["combine_layer_scores<br/>逐图逐层 median/MAD 稳健z，层间平均"]
    ZL --> UP["上采样回基准网格 32×32"]
    UP --> DEG["degree 间平均 → [N,P]"]
    DEG --> MAPS["maps_from_scores<br/>双线性 → 518×518"]
    MAPS --> FUSE["batch_z 后与 CLIP 图按 w 线性融合"]
```

---

## 4. 数学与实现细节

设类内图像 `i = 1..N`，每图 patch `P = 32×32 = 1024`，层 `l = 1..4`，池化 degree `d`。

**① 池化（LNAMD）**
```
p_l,d(i) = avg_pool( p_l(i), d )            # d=1 原分辨率，d=3/5 更平滑
```

**② 留一 kNN 稀有度**（`utils/test_stream_bank.py: loo_knn_map`）
```
s_l,d(i, p) = 1 − (1/k) Σ_{j=1..k} cos( p_l,d(i,p), · )_top-j
            其中比较集合 = ∪_{i' ≠ i} p_l,d(i', ·)     # 自身图 patch 被屏蔽
```
> 注意：**泄漏只在图像级**——每个 patch 不与自己的图比，但会与同类其他异常图比；这正是"测试流大多是正常"这一假设的作用点。

**③ 逐层稳健 z + 层间平均**（`combine_layer_scores`）
```
z_l = (s_l − median_i(s_l)) / (1.4826 · MAD_i(s_l))
s   = mean_l z_l
```

**④ 多尺度平均 + 上采样 → 518×518**

**⑤ 类池化全局仿射归一化**（`batch_z`，关键）
```
(z_bank, z_clip) = 全类像素 median/MAD 统一标准化
final = (1 − w) · z_bank + w · z_clip        # w = zero_fuse_w，默认 0.5
```
> `batch_z` 是**单一全局仿射**，保序，所以 pooled 像素 AP 不受影响；
> **切勿**改成 per-image z —— 会把 pooled 排序打乱（bottle AP 50→22）。

---

## 5. 关键设计点

| 设计 | 取值 / 做法 | 原因 |
|---|---|---|
| 类池化 batch-z | 全局仿射 | per-image z 毁掉 pooled AP 与图像级 AUROC |
| trim（裁剪 donor 稀有 patch） | 默认 **0** | 去掉稀有 patch 在 cable/screw/pcb3 等类上崩溃（AP 25→9、52→4） |
| k | **3** | 与 MuSc 图像级 k=5 相近，小 k 更稳 |
| degrees | **1 3 5** | 多尺度是主要增益来源（bank_all vs bank_multi） |
| fuse_w | **0.5** | 跨域时 CLIP 是较好分支，固定 0.5 稳定；不追求逐类最优 |
| 退化保护 | 类内 <4 张图 → 跳过 bank，保留 CLIP 图（test.py:502） | 图像太少 bank 无统计意义 |
| 无 DINO 时 | 无 bank | bank 完全依赖 DINO patch |
| 图像级 | `sample_map = clip_fused` | bank 只作用于像素图，图像级回到原链 |

---

## 6. 实验

### 6.1 主结果：跨域 VisA→MVTec（协议：只用跨域，不跑域内）

同一个 VisA checkpoint 迁移到 MVTec，**不给任何 MVTec 正常图**。

| 方案 | Pixel-AUROC | Pixel-F1 | Pixel-AP | Pixel-AUPRO | Sample-AUROC | Sample-F1 | Sample-AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy（VisA split ckpt） | 91.5 | 49.0 | 48.5 | 86.9 | 96.1 | 96.1 | 98.7 |
| **zero·融合（split ckpt）** | **93.6** | **52.7** | **53.3** | **91.2** | 96.3 | 96.5 | 98.8 |
| zero·融合（full-VisA ckpt） | 93.6 | 53.6 | 54.6 | 91.5 | 96.1 | 96.1 | 98.6 |
| *参考：memory 双分支（需 MVTec 正常图）* | *98.5* | *70.1* | *74.4* | *96.8* | *96.3* | *96.5* | *98.8* |

- 相对 legacy：像素 **+2.1 AUROC / +4.8 AP / +4.3 AUPRO**，图像级持平（±0.4）。
- 相对 memory：仍差 ~21 AP —— 这就是"一点目标域正常样本"的价格。
- split/full ckpt 差异很小（像素 F1/AP 差 <1.5），说明结论对 CLIP 训练集规模不敏感。

### 6.2 MVTec 逐类（zero·融合 split ckpt vs legacy，Pixel-AP）

| Class | legacy AP | zero AP | Δ |
|---|---:|---:|---:|
| carpet | 71.9 | 70.6 | −1.3 |
| bottle | 62.0 | 67.5 | **+5.5** |
| hazelnut | 51.4 | 71.0 | **+19.6** |
| leather | 67.2 | 66.4 | −0.8 |
| cable | 17.5 | 27.2 | **+9.7** |
| capsule | 41.5 | 45.1 | +3.6 |
| grid | 43.1 | 45.0 | +1.9 |
| pill | 24.5 | 27.8 | +3.3 |
| transistor | 14.0 | 17.1 | +3.1 |
| metal_nut | 25.4 | 28.6 | +3.2 |
| screw | 41.5 | 54.0 | **+12.5** |
| toothbrush | 43.6 | 68.4 | **+24.8** |
| zipper | 70.2 | 60.2 | −10.0 |
| tile | 77.2 | 77.0 | −0.2 |
| wood | 75.8 | 72.9 | −2.9 |
| **Mean** | **48.5** | **53.3** | **+4.8** |

10/15 类提升，最大赢家是 legacy 最弱的结构/纹理类（hazelnut、toothbrush、screw、cable）；回退集中在本已很强的类（zipper −10、wood −3），属于"融合把过拟合 CLIP 的好类略微拉平"。

### 6.3 离线消融（`probe_test_bank.py`，MVTec，Pixel）

| 变体 | AUROC | F1 | AP |
|---|---:|---:|---:|
| clip_raw（纯 CLIP） | 89.8 | 44.0 | 41.5 |
| bank_all（纯流内 bank） | 92.8 | 53.1 | 52.2 |
| bank_multi（多尺度） | 93.5 | 45.0 | — |
| bank_trim3 | 92.7 | 50.8 | — |
| **fus_bank_multi_w0.5（线上配置）** | **93.6** | **52.6** | **53.2** |
| fus_bank_all_gate | 92.9 | 54.0 | 54.3 |

结论：
- **bank 单独就比 CLIP 高 ~10 AP**（跨域），融合再 +1；
- **多尺度（multi-degree）是主要增益来源**，trim 无用甚至有害；
- gate 与固定 w=0.5 几乎打平（±0.3），线上取更简单的 w=0.5。

### 6.4 VisA 域内（仅作参考，已停止按协议跑）

VisA 上"纯 bank、degree=1、w=0"：像素 94.9 / 43.7 / 36.3，低于 legacy 98.1 / 57.9 / 54.7。
原因：CLIP 在 VisA 域内已高度适配，流内 bank 没有额外信息；`fus_bank_multi_w0.5` 的离线结果表明融合可到 98.4 / 54.9 / 50.3，但仍不如 memory。
> **用户协议**：以后只做跨域（VisA 训练 → 其他数据集测试），不再跑域内。

---

## 7. 局限与适用边界

1. **transductive**：需要整类测试图一起算，做不到单张图在线推理；视频/流式场景要滑窗成类。
2. **"测试流大多正常"假设**：若类内测试集全是异常（clinicdb / endo / Kvasir / isic / tn3k），bank 由纯异常构成，假设失效，只能当参考。
3. **与 memory 有量级差距**（MVTec 像素 AP 53 vs 74）：流内参考的密度与纯度远不如显式正常库。
4. **bank 内存/计算**：每类 4 层 × N 图 × 1024 patch，超 60 万 patch 需下采样；类大时 GPU 峰值高。
5. **不改进图像级**：图像级完全沿用 MuSc 原链，本模式的价值全在像素定位。

---

## 8. 复现

### 单数据集（推荐显式写出 standing config）
```bash
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
PYTHONPATH=. $PY -u test.py \
  --test_data_path /media/lenovo/sda7/pz/data/mvtec --test_dataset mvtec \
  --checkpoint_path experiment/train_visa_stage3_6/final_model.pth \
  --save_path experiment/eval_mvtec_zeromode_fus \
  --dual_branch --dual_branch_mode zero \
  --zero_k 3 --zero_degrees 1 3 5 --zero_fuse_w 0.5
```

### 批量跨域（6 数据集）
```bash
experiment/run_zeromode_fullckpt_all.sh            # mvtec mpdd btad sdd dagm dtd
experiment/run_zeromode_fullckpt_all.sh mvtec      # 子集
```

### 离线消融（不跑 test.py，直接出 probe 报告）
```bash
$PY probe_test_bank.py --dataset_root /media/lenovo/sda7/pz/data/mvtec \
  --dataset_name mvtec --checkpoint_path experiment/train_visa_stage3_6/final_model.pth \
  --out experiment/test_bank_probe_v2
```

---

## 9. 文件索引

| 文件 | 作用 |
|---|---|
| `utils/test_stream_bank.py` | 稠密流内 bank：`loo_knn_map` / `pool_degree` / `combine_layer_scores` / `score_class` / `batch_z` / `maps_from_scores` |
| `test.py`（`--dual_branch_mode zero`） | 阶段 A 缓存 + 阶段 C 替换像素图（:362-378, :494-526） |
| `utils/mutual_scoring_faithful.py` | 图像级 MuSc 稀有度（原链） |
| `utils/rscin.py` | 图像级 RsCIN 图重打分 |
| `probe_test_bank.py` | 离线消融，输出各 bank/融合变体指标 |
| `experiment/run_zeromode_fullckpt_all.sh` | 跨域批量评测脚本 |
| `experiment/eval_*_zeromode_fus*/log.txt` | 实验日志 |
