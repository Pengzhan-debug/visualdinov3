"""Offline verification: are DINOv3 patch-memory maps complementary to CLIP maps?

No training. Uses an existing VisualAD checkpoint for the CLIP branch and a
training-free DINOv3 patch memory built from the *train* split (normal images).

For each class:
  1. sample normals from meta['train'] -> split into memory / calibration
  2. build DINOv3 patch memory (layers 6/12/18/24)
  3. standardize both branches with calibration-normal statistics
  4. evaluate CLIP / DINO / fusion variants on meta['test']
  5. report pixel + image metrics and complementarity diagnostics

Example:
    python evaluate_dual_branch.py \
        --test_data_path /media/lenovo/sda7/pz/data/mvtec --test_dataset mvtec \
        --memory_data_path /media/lenovo/sda7/pz/data/mvtec --memory_dataset mvtec \
        --checkpoint_path experiment/train_visa_stage3_6/final_model.pth
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from skimage import measure
from tabulate import tabulate

from dataset import Dataset
from utils.clip_branch import compute_clip_maps, consistency_fusion, load_clip_branch
from utils.dino_memory import (
    ClassPatchMemory,
    DINOv3PatchFeatures,
    combine_layer_maps,
    map_stats,
    resize_maps,
)
from utils.logger import get_logger
from utils.scoring import reduce_anomaly_map
from utils.transforms import get_transform

try:
    _TRAPZ = np.trapezoid  # NumPy >= 2.0
except AttributeError:  # pragma: no cover - older NumPy
    _TRAPZ = np.trapz


# ----------------------------------------------------------------------------
# basic helpers
# ----------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def fmt(value, spec=".3f"):
    return "-" if value is None else format(value, spec)


def rank_normalize(x):
    """Per-image rank normalization to [0, 1]."""
    flat = x.flatten()
    if flat.numel() <= 1:
        return torch.zeros_like(x)
    order = flat.argsort().argsort().float()
    return (order / (flat.numel() - 1)).view_as(x)


def top_ratio_mask(x, ratio):
    """Boolean mask of the top ``ratio`` fraction of a 2D map."""
    flat = x.flatten()
    k = max(1, int(flat.numel() * ratio))
    thr = flat.topk(k).values[-1]
    return flat >= thr


def pearson(a, b):
    a = a.flatten().float()
    b = b.flatten().float()
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    if float(denom) < 1e-12:
        return 0.0
    return float((a * b).sum() / denom)


def gate_stats(collected, mem):
    """Label-free cross-confirmation rates between the two branches.

    ``clip_conf`` = fraction of DINO-flagged pixels (z > dino_thr) that CLIP
    also flags; ``dino_conf`` is the symmetric quantity.  A CLIP branch that is
    aligned with the (in-domain) DINO memory confirms most DINO detections.
    """
    n_d = n_c = both = 0.0
    for it in collected:
        c_hi = it["clip_z"].flatten() > mem["clip_thr"]
        d_hi = it["dino_z"].flatten() > mem["dino_thr"]
        n_d += float(d_hi.sum())
        n_c += float(c_hi.sum())
        both += float((c_hi & d_hi).sum())
    count_both = both
    return {
        "clip_conf": count_both / max(n_d, 1.0),
        "dino_conf": count_both / max(n_c, 1.0),
        "n_dino_hi": n_d,
        "n_clip_hi": n_c,
    }


def fast_pro_score(masks, amaps, max_step=50, expect_fpr=0.3):
    """Faster PRO (AUPRO) with region labeling done once."""
    if masks.sum() == 0:
        return None
    n = masks.shape[0]
    regions = []
    for i in range(n):
        labeled = measure.label(masks[i])
        regions.append([r.coords for r in measure.regionprops(labeled)])

    vmin, vmax = float(amaps.min()), float(amaps.max())
    if vmax - vmin < 1e-12:
        return None
    thresholds = np.linspace(vmin, vmax, max_step + 1)[:-1]
    total_fp = float((~masks).sum())

    pros, fprs = [], []
    for th in thresholds:
        pred = amaps > th
        pro_vals = []
        for i, regs in enumerate(regions):
            if not regs:
                continue
            p = pred[i]
            for coords in regs:
                pro_vals.append(float(p[coords[:, 0], coords[:, 1]].mean()))
        pros.append(mean(pro_vals) if pro_vals else 0.0)
        fprs.append(float((pred & ~masks).sum()) / max(total_fp, 1.0))

    pros = np.asarray(pros, dtype=np.float64)
    fprs = np.asarray(fprs, dtype=np.float64)
    valid = fprs <= expect_fpr
    if valid.sum() < 2:
        return None
    f, p = fprs[valid], pros[valid]
    f = (f - f.min()) / max(f.max() - f.min(), 1e-12)
    order = np.argsort(f)
    return float(_TRAPZ(p[order], f[order]))


def class_metrics(maps, masks, labels, scores, do_aupro, max_pro_step):
    """Metrics for one class and one variant."""
    pr_px = np.concatenate([m.reshape(-1) for m in maps]).astype(np.float32)
    gt_px = masks.reshape(-1)
    pixel_ok = gt_px.size > 0 and gt_px.min() != gt_px.max()

    if pixel_ok:
        pixel_auroc = float(roc_auc_score(gt_px, pr_px))
        pixel_ap = float(average_precision_score(gt_px, pr_px))
        prec, rec, _ = precision_recall_curve(gt_px, pr_px)
        pixel_f1 = float(np.max(2 * prec * rec / (prec + rec + 1e-8)))
    else:
        pixel_auroc = pixel_ap = pixel_f1 = 0.0

    pixel_aupro = None
    if do_aupro:
        pixel_aupro = fast_pro_score(masks, np.stack(maps), max_step=max_pro_step)
        if pixel_aupro is not None:
            pixel_aupro *= 100.0

    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.size > 0 and labels.min() != labels.max():
        sample_auroc = float(roc_auc_score(labels, scores))
        sample_ap = float(average_precision_score(labels, scores))
        prec, rec, _ = precision_recall_curve(labels, scores)
        sample_f1 = float(np.max(2 * prec * rec / (prec + rec + 1e-8)))
    else:
        sample_auroc = sample_ap = sample_f1 = 0.0

    return {
        "pixel_auroc": pixel_auroc * 100.0,
        "pixel_f1": pixel_f1 * 100.0,
        "pixel_ap": pixel_ap * 100.0,
        "pixel_aupro": pixel_aupro,
        "sample_auroc": sample_auroc * 100.0,
        "sample_f1": sample_f1 * 100.0,
        "sample_ap": sample_ap * 100.0,
    }


# ----------------------------------------------------------------------------
# memory / calibration
# ----------------------------------------------------------------------------
def load_images(ds, indices, batch_size, device):
    for start in range(0, len(indices), batch_size):
        chunk = indices[start:start + batch_size]
        items = [ds[i] for i in chunk]
        images = torch.stack([it["img"] for it in items]).to(device)
        yield images


def build_class_memory(cls, indices, mem_ds, extractor, clip_branch, args, device):
    """Build one class's DINO memory and normal calibration statistics."""
    rng = random.Random(args.seed + (abs(hash(cls)) % 100000))
    if len(indices) > args.max_normal_per_class:
        indices = rng.sample(indices, args.max_normal_per_class)
    indices = list(indices)

    if len(indices) < 4:
        raise ValueError(f"Class {cls} needs >=4 normal images, got {len(indices)}")
    n_calib = max(2, int(round(len(indices) * args.calib_ratio)))
    n_calib = min(n_calib, len(indices) - 2)
    mem_idx = indices[:-n_calib]
    calib_idx = indices[-n_calib:]

    # ---- DINO features for memory / calibration images ----
    mem_feats = [[] for _ in args.layers]
    calib_feats = [[] for _ in args.layers]
    for images in load_images(mem_ds, mem_idx, args.batch_size, device):
        feats = extractor(images)
        for l, f in enumerate(feats):
            mem_feats[l].append(f.cpu())
    for images in load_images(mem_ds, calib_idx, args.batch_size, device):
        feats = extractor(images)
        for l, f in enumerate(feats):
            calib_feats[l].append(f.cpu())

    mem_feats = [torch.cat(f, dim=0) for f in mem_feats]
    calib_feats = [torch.cat(f, dim=0) for f in calib_feats]

    memory = ClassPatchMemory(
        max_patches_per_layer=args.max_patches_per_layer,
        knn_k=args.knn_k,
        seed=args.seed,
    ).build(mem_feats)

    memory.to(device)
    calib_layer_maps = memory.score([f.to(device) for f in calib_feats])
    dino_stats = map_stats(calib_layer_maps)
    dino_calib = combine_layer_maps(calib_layer_maps, dino_stats).cpu()

    # ---- CLIP calibration maps (normal images only) ----
    clip_calib = []
    for images in load_images(mem_ds, calib_idx, 1, device):
        maps, _ = compute_clip_maps(clip_branch, images)
        clip_calib.append(consistency_fusion([m[0] for m in maps]).cpu())
    clip_calib = torch.stack(clip_calib, dim=0)

    clip_mean = float(clip_calib.mean())
    clip_std = float(clip_calib.std().clamp_min(1e-6))
    clip_stats = (clip_mean, clip_std)
    dino_map_mean = float(dino_calib.mean())
    dino_map_std = float(dino_calib.std().clamp_min(1e-6))
    dino_stats_map = (dino_map_mean, dino_map_std)

    # Thresholds are expressed in the *standardized* space used at test time.
    clip_p99 = float(np.percentile(clip_calib.numpy(), 99.0))
    dino_p99 = float(np.percentile(dino_calib.numpy(), 99.0))
    clip_thr = (clip_p99 - clip_mean) / clip_std
    dino_thr = (dino_p99 - dino_map_mean) / dino_map_std

    return {
        "memory": memory,
        "dino_stats": dino_stats,          # per-layer (mean, std)
        "dino_norm": dino_stats_map,
        "clip_norm": clip_stats,
        "clip_thr": clip_thr,
        "dino_thr": dino_thr,
        "n_memory": len(mem_idx),
        "n_calib": len(calib_idx),
    }


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser("Dual-branch complementarity verification")
    parser.add_argument("--checkpoint_path", type=str,
                        default="/media/lenovo/sda6/data/pz/visualad_dinov3/experiment/train_visa_stage3_6/final_model.pth")
    parser.add_argument("--test_data_path", type=str, default="/media/lenovo/sda7/pz/data/mvtec")
    parser.add_argument("--test_dataset", type=str, default="mvtec")
    parser.add_argument("--memory_data_path", type=str, default=None)
    parser.add_argument("--memory_dataset", type=str, default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--max_normal_per_class", type=int, default=80)
    parser.add_argument("--calib_ratio", type=float, default=0.15)
    parser.add_argument("--max_patches_per_layer", type=int, default=20000)
    parser.add_argument("--knn_k", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--fusion_weights", type=float, nargs="+", default=[0.25, 0.5, 0.75],
                        help="weights on the CLIP map in z-score fusion")
    parser.add_argument("--max_pro_step", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_per_class", type=int, default=0,
                        help="smoke test: only first N test images per class")
    parser.add_argument("--gate_w", type=float, default=0.5,
                        help="max CLIP contribution in the agreement gate")
    parser.add_argument("--gate_a", type=float, default=1.0,
                        help="DINO z level where the agreement gate opens")
    parser.add_argument("--gate_tau", type=float, default=0.5,
                        help="softness of the agreement gate")
    parser.add_argument("--gate_slope", type=float, default=1.5,
                        help="slope from CLIP cross-confirmation rate to CLIP weight")
    parser.add_argument("--gate_offset", type=float, default=-0.1,
                        help="offset of the CLIP-weight linear mapping")
    parser.add_argument("--gate_lo", type=float, default=0.15)
    parser.add_argument("--gate_hi", type=float, default=0.8)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    memory_data_path = args.memory_data_path or args.test_data_path
    memory_dataset = args.memory_dataset or args.test_dataset
    tag = args.tag or f"{memory_dataset}2{args.test_dataset}"
    save_dir = args.save_dir or os.path.join("experiment", "dual_branch_eval", tag)
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(save_dir)

    # checkpoint config is needed before transforms
    logger.info("Loading CLIP branch from %s", args.checkpoint_path)
    clip_branch = load_clip_branch(args.checkpoint_path, device)
    args.layers = list(clip_branch["features_list"]) if args.layers is None else args.layers

    class _A:
        pass
    targs = _A()
    targs.image_size = clip_branch["image_size"]
    preprocess, target_transform = get_transform(targs)

    mem_ds = Dataset(memory_data_path, preprocess, target_transform,
                     dataset_name=memory_dataset, mode="train")
    test_ds = Dataset(args.test_data_path, preprocess, target_transform,
                      dataset_name=args.test_dataset, mode="test")

    mem_groups = OrderedDict()
    for i, d in enumerate(mem_ds.data_all):
        mem_groups.setdefault(d["cls_name"], []).append(i)
    test_groups = OrderedDict()
    for i, d in enumerate(test_ds.data_all):
        test_groups.setdefault(d["cls_name"], []).append(i)

    logger.info("Memory set: %s | Test set: %s", dict((k, len(v)) for k, v in mem_groups.items()),
                dict((k, len(v)) for k, v in test_groups.items()))

    logger.info("Loading frozen DINOv3 ViT-L/16 (layers %s)", args.layers)
    extractor = DINOv3PatchFeatures(layers=args.layers, device=args.device).eval()

    # variants
    variant_names = ["clip", "dino"]
    for w in args.fusion_weights:
        variant_names.append(f"z_w{w:g}")
    variant_names += ["max_z", "rank_w0.5", "rank_max", "gate_agree", "gate_reliab"]
    aupro_variants = {"clip", "dino", "gate_agree", "gate_reliab"}
    for w in args.fusion_weights:
        if abs(w - 0.5) < 1e-9:
            aupro_variants.add(f"z_w{w:g}")
    aupro_variants.add("rank_w0.5")

    per_class = OrderedDict()
    diag_rows = []

    for cls, test_idx in test_groups.items():
        if cls not in mem_groups:
            logger.warning("Class %s has no train normals; skipping", cls)
            continue
        if args.limit_per_class > 0:
            norm = [i for i in test_idx if int(test_ds.data_all[i]["anomaly"]) == 0]
            anom = [i for i in test_idx if int(test_ds.data_all[i]["anomaly"]) == 1]
            half = max(1, args.limit_per_class // 2)
            test_idx = norm[:half] + anom[:half]

        logger.info("=== %s | train normals %d | test %d ===", cls, len(mem_groups[cls]), len(test_idx))
        mem = build_class_memory(cls, mem_groups[cls], mem_ds, extractor, clip_branch, args, device)
        logger.info("  memory %d imgs, calib %d imgs, clip_thr %.3f, dino_thr %.3f",
                    mem["n_memory"], mem["n_calib"], mem["clip_thr"], mem["dino_thr"])

        variant_maps = {name: [] for name in variant_names}
        variant_scores = {name: [] for name in variant_names}
        masks, labels = [], []

        diag = {"corr": [], "top1_iou": [], "clip_recall": [], "dino_recall": [],
                "union_recall": [], "dino_rescue": [], "clip_rescue": []}
        collected = []  # per-image standardized maps, kept for post-hoc gating

        for idx in test_idx:
            item = test_ds[idx]
            image = item["img"].unsqueeze(0).to(device)
            gt = item["img_mask"]
            gt = gt.squeeze(0).squeeze(0) if gt.dim() == 3 else gt.squeeze(0)
            gt = (gt > 0.5).cpu().numpy().astype(bool)
            label = int(item["anomaly"])

            clip_layers, _ = compute_clip_maps(clip_branch, image)
            clip_map = consistency_fusion([m[0] for m in clip_layers]).cpu()

            dino_feats = extractor(image)
            dino_layers = mem["memory"].score(dino_feats)
            dino_map = combine_layer_maps(dino_layers, mem["dino_stats"])[0]
            dino_map = resize_maps(dino_map.unsqueeze(0), clip_branch["image_size"])[0].cpu()

            clip_z = (clip_map - mem["clip_norm"][0]) / mem["clip_norm"][1]
            dino_z = (dino_map - mem["dino_norm"][0]) / mem["dino_norm"][1]

            collected.append({"clip_z": clip_z, "dino_z": dino_z, "label": label})
            masks.append(gt)
            labels.append(label)

            # ---- complementarity diagnostics ----
            diag["corr"].append(pearson(clip_z, dino_z))
            tc = top_ratio_mask(clip_z, 0.01)
            td = top_ratio_mask(dino_z, 0.01)
            inter = (tc & td).sum().item()
            union = (tc | td).sum().item()
            diag["top1_iou"].append(inter / max(union, 1))
            if label == 1 and gt.any():
                cf = clip_z.flatten()
                df = dino_z.flatten()
                gf = torch.from_numpy(gt).flatten()
                c_pos = cf[gf] > mem["clip_thr"]
                d_pos = df[gf] > mem["dino_thr"]
                diag["clip_recall"].append(float(c_pos.float().mean()))
                diag["dino_recall"].append(float(d_pos.float().mean()))
                diag["union_recall"].append(float((c_pos | d_pos).float().mean()))
                diag["dino_rescue"].append(float(((~c_pos) & d_pos).float().mean()))
                diag["clip_rescue"].append(float((c_pos & (~d_pos)).float().mean()))

            del image, clip_layers, dino_feats, dino_layers

        # ---- unsupervised gate statistics over the test images (no labels) ----
        stat = gate_stats(collected, mem)
        w_gate = float(min(max(
            args.gate_slope * stat["clip_conf"] + args.gate_offset,
            args.gate_lo), args.gate_hi))
        logger.info("  gate: clip_conf %.3f dino_conf %.3f -> w_reliab %.3f",
                    stat["clip_conf"], stat["dino_conf"], w_gate)

        for it in collected:
            clip_z, dino_z = it["clip_z"], it["dino_z"]
            rank_c = rank_normalize(clip_z)
            rank_d = rank_normalize(dino_z)
            agree = torch.sigmoid((dino_z - args.gate_a) / args.gate_tau)

            maps_this = {
                "clip": clip_z,
                "dino": dino_z,
                "max_z": torch.maximum(clip_z, dino_z),
                "rank_w0.5": 0.5 * rank_c + 0.5 * rank_d,
                "rank_max": torch.maximum(rank_c, rank_d),
                "gate_agree": dino_z + args.gate_w * clip_z * agree,
                "gate_reliab": w_gate * clip_z + (1.0 - w_gate) * dino_z,
            }
            for w in args.fusion_weights:
                maps_this[f"z_w{w:g}"] = w * clip_z + (1.0 - w) * dino_z

            for name in variant_names:
                m = maps_this[name].float()
                variant_maps[name].append(m)
                variant_scores[name].append(
                    float(reduce_anomaly_map(m, mode="topk_mean", topk_ratio=0.01))
                )
        collected = []
        masks_np = np.stack(masks)

        rows = OrderedDict()
        for name in variant_names:
            do_aupro = name in aupro_variants
            m = class_metrics(
                [x.numpy() for x in variant_maps[name]],
                masks_np,
                labels,
                variant_scores[name],
                do_aupro=do_aupro,
                max_pro_step=args.max_pro_step,
            )
            rows[name] = m
        per_class[cls] = rows

        diag_rows.append({
            "class": cls,
            "n": len(test_idx),
            "corr": mean(diag["corr"]),
            "top1_iou": mean(diag["top1_iou"]),
            "clip_recall": mean(diag["clip_recall"]),
            "dino_recall": mean(diag["dino_recall"]),
            "union_recall": mean(diag["union_recall"]),
            "dino_rescue": mean(diag["dino_rescue"]),
            "clip_rescue": mean(diag["clip_rescue"]),
            "clip_conf": stat["clip_conf"],
            "dino_conf": stat["dino_conf"],
            "w_reliab": w_gate,
        })
        logger.info("  %s metrics: %s", cls,
                    json.dumps({k: {kk: (round(vv, 2) if vv is not None else None)
                                    for kk, vv in v.items()} for k, v in rows.items()}))

        # free memory before next class
        mem["memory"].memory = []
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- summary table ----
    summary = OrderedDict()
    for name in variant_names:
        summary[name] = {
            key: mean([per_class[c][name][key] for c in per_class])
            for key in ["pixel_auroc", "pixel_f1", "pixel_ap", "pixel_aupro",
                        "sample_auroc", "sample_f1", "sample_ap"]
        }

    table = []
    for name, m in summary.items():
        def f(v):
            return "-" if v is None else f"{v:.1f}"
        table.append([name, f(m["pixel_auroc"]), f(m["pixel_f1"]), f(m["pixel_ap"]),
                      f(m["pixel_aupro"]), f(m["sample_auroc"]), f(m["sample_f1"]), f(m["sample_ap"])])
    logger.info("\n%s", tabulate(
        table,
        headers=["Variant", "Pixel-AUROC", "Pixel-F1", "Pixel-AP", "Pixel-AUPRO",
                 "Sample-AUROC", "Sample-F1", "Sample-AP"],
        tablefmt="pipe",
    ))

    diag_table = [[
        r["class"], r["n"], fmt(r["corr"], "+.3f"), fmt(r["top1_iou"]),
        fmt(r["clip_recall"]), fmt(r["dino_recall"]), fmt(r["union_recall"]),
        fmt(r["dino_rescue"]), fmt(r["clip_rescue"]),
        fmt(r["clip_conf"]), fmt(r["dino_conf"]), fmt(r["w_reliab"]),
    ] for r in diag_rows]
    logger.info("\n%s", tabulate(
        diag_table,
        headers=["Class", "N", "corr", "top1-IoU", "CLIP-recall", "DINO-recall",
                 "union-recall", "DINO-rescue", "CLIP-rescue",
                 "CLIP-conf", "DINO-conf", "w_reliab"],
        tablefmt="pipe",
    ))

    diag_mean = {
        key: mean([r[key] for r in diag_rows])
        for key in ["corr", "top1_iou", "clip_recall", "dino_recall",
                    "union_recall", "dino_rescue", "clip_rescue"]
    }
    logger.info("Mean: corr=%+.3f top1-IoU=%.3f CLIP-recall=%.3f DINO-recall=%.3f "
                "union-recall=%.3f DINO-rescue=%.3f CLIP-rescue=%.3f",
                diag_mean["corr"], diag_mean["top1_iou"], diag_mean["clip_recall"],
                diag_mean["dino_recall"], diag_mean["union_recall"],
                diag_mean["dino_rescue"], diag_mean["clip_rescue"])

    out = {
        "config": vars(args),
        "summary": summary,
        "per_class": per_class,
        "diagnostics_per_class": diag_rows,
        "diagnostics_mean": diag_mean,
    }
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    logger.info("Saved %s", os.path.join(save_dir, "results.json"))


if __name__ == "__main__":
    main()
