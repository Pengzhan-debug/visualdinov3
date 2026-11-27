"""Pure zero-shot dual-branch probe: **no target-domain normal images**.

Compares, on the test split only:
  * the zero-shot CLIP branch (existing VisualAD checkpoint),
  * a reference-free DINOv3 structural branch (utils/dino_zeroshot.py),
  * two label-free standardization regimes (no normal images either way):
      per-image  (x - median) / MAD          -- strictly inductive
      batch      (x - median) / MAD over the class's test maps -- transductive
  * several label-free fusion rules (fixed weight, max/sum, agreement gate,
    reliability gate from cross-branch agreement, anomaly-type routing).

Nothing is trained; no normal image, label or mask is used to build a score or a
threshold. Masks/labels are only read to compute metrics at the end.

Example:
    python evaluate_zero_shot_probe.py \
        --test_data_path /media/lenovo/sda7/pz/data/mvtec --test_dataset mvtec \
        --checkpoint_path experiment/train_visa_split_stage3_6/final_model.pth
"""

from __future__ import annotations

import argparse
import json
import os
from collections import OrderedDict

import numpy as np
import torch

from dataset import Dataset
from evaluate_dual_branch import class_metrics, mean, pearson, set_seed, top_ratio_mask
from utils.clip_branch import compute_clip_maps, consistency_fusion, load_clip_branch
from utils.dino_memory import DINOv3PatchFeatures, resize_maps
from utils.dino_zeroshot import combine_intra_layers, robust_z, score_layers
from utils.logger import get_logger
from utils.scoring import reduce_anomaly_map
from utils.transforms import get_transform


# ----------------------------------------------------------------------------
# label-free helpers
# ----------------------------------------------------------------------------
def batch_z(maps):
    """Standardize a list of maps with statistics pooled over the test class.

    Transductive but label-free and normal-free: it only uses the test images
    being scored, never their labels and never a normal reference set.  It is a
    single global affine transform, so pooled pixel ranking (AP/AUROC) is
    preserved exactly; do NOT clamp -- that saturates the top pixels.
    """
    allpix = torch.cat([m.flatten().float() for m in maps])
    med = allpix.median()
    mad = (allpix - med).abs().median().clamp_min(1e-6)
    return [(m.float() - med) / (1.4826 * mad) for m in maps]


def per_image_overlap(dino_z, clip_z, ratio=0.01):
    """Fraction of DINO's top-``ratio`` pixels that CLIP also flags."""
    td = top_ratio_mask(dino_z, ratio)
    tc = top_ratio_mask(clip_z, ratio)
    return float((td & tc).sum()) / max(float(td.sum()), 1.0)


def route_map(z_d, z_c, thr=1.0, w_both=0.3, w_c=0.6):
    """Anomaly-type routing instead of a single scalar weight."""
    both = (z_d > thr) & (z_c > thr)
    only_c = (z_c > thr) & ~(z_d > thr)
    only_d = (z_d > thr) & ~(z_c > thr)
    m = 0.5 * (z_d + z_c)
    m = torch.where(only_d, z_d, m)
    m = torch.where(only_c, w_c * z_c, m)
    m = torch.where(both, z_d + w_both * z_c, m)
    return m


def gate_weight(overlap, slope, offset, lo, hi):
    return float(min(max(slope * overlap + offset, lo), hi))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser("Zero-shot (reference-free) dual-branch probe")
    parser.add_argument("--checkpoint_path", type=str,
                        default="experiment/train_visa_split_stage3_6/final_model.pth")
    parser.add_argument("--test_data_path", type=str, default="/media/lenovo/sda7/pz/data/mvtec")
    parser.add_argument("--test_dataset", type=str, default="mvtec")
    parser.add_argument("--methods", type=str, nargs="+",
                        default=["self_knn", "rarity", "local_smooth"],
                        help="intra-image structural scoring methods to compare")
    parser.add_argument("--lowrank_k", type=int, default=16)
    parser.add_argument("--classes", type=str, nargs="+", default=None)
    parser.add_argument("--limit_per_class", type=int, default=0,
                        help="smoke test: half normal / half anomaly per class")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="images per forward pass (CLIP + DINOv3)")
    parser.add_argument("--gate_slope", type=float, default=1.5)
    parser.add_argument("--gate_offset", type=float, default=-0.1)
    parser.add_argument("--gate_lo", type=float, default=0.15)
    parser.add_argument("--gate_hi", type=float, default=0.80)
    parser.add_argument("--max_pro_step", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    save_dir = args.save_dir or os.path.join("experiment", "zero_shot_probe", args.test_dataset)
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(save_dir)

    logger.info("Loading CLIP branch from %s", args.checkpoint_path)
    clip_branch = load_clip_branch(args.checkpoint_path, device)
    image_size = clip_branch["image_size"]

    class _A:
        pass
    targs = _A()
    targs.image_size = image_size
    preprocess, target_transform = get_transform(targs)

    test_ds = Dataset(args.test_data_path, preprocess, target_transform,
                      dataset_name=args.test_dataset, mode="test")
    test_groups = OrderedDict()
    for i, d in enumerate(test_ds.data_all):
        test_groups.setdefault(d["cls_name"], []).append(i)
    logger.info("Test set: %s", {k: len(v) for k, v in test_groups.items()})

    logger.info("Loading frozen DINOv3 ViT-L/16 (layers %s)", clip_branch["features_list"])
    extractor = DINOv3PatchFeatures(layers=clip_branch["features_list"], device=args.device).eval()

    m0 = args.methods[0]
    dino_names = [f"dino_{m}" for m in args.methods]
    variant_names = (["clip_raw", "clip_pz", "clip_bz"]
                     + [f"{n}_pz" for n in dino_names]
                     + [f"{n}_bz" for n in dino_names]
                     + ["pz_w0.5", "pz_gate_reliab", "pz_route"]
                     + ["bz_w0.25", "bz_w0.5", "bz_w0.75", "bz_union_max",
                        "bz_sum", "bz_gate_agree", "bz_gate_reliab", "bz_route"])
    aupro_variants = {"clip_raw", "clip_bz", f"dino_{m0}_bz",
                      "bz_w0.5", "bz_gate_reliab", "bz_route"}

    per_class = OrderedDict()
    diag_rows = []

    with torch.no_grad():
        for cls, test_idx in test_groups.items():
            if args.classes and cls not in args.classes:
                continue
            if args.limit_per_class > 0:
                norm = [i for i in test_idx if int(test_ds.data_all[i]["anomaly"]) == 0]
                anom = [i for i in test_idx if int(test_ds.data_all[i]["anomaly"]) == 1]
                half = max(1, args.limit_per_class // 2)
                test_idx = norm[:half] + anom[:half]

            logger.info("=== %s | test %d ===", cls, len(test_idx))

            collected = []  # clip_raw, dino_raw per method, label, mask
            masks, labels = [], []
            for start in range(0, len(test_idx), args.batch_size):
                chunk = test_idx[start:start + args.batch_size]
                items = [test_ds[i] for i in chunk]
                images = torch.stack([it["img"] for it in items]).to(device)

                clip_layers, _ = compute_clip_maps(clip_branch, images)
                feats = extractor(images)
                dino_layers = score_layers(feats, args.methods, args.lowrank_k)

                for j, item in enumerate(items):
                    gt = item["img_mask"]
                    gt = gt.squeeze(0).squeeze(0) if gt.dim() == 3 else gt.squeeze(0)
                    gt = (gt > 0.5).cpu().numpy().astype(bool)
                    label = int(item["anomaly"])

                    clip_raw = consistency_fusion(
                        [m[j] for m in clip_layers]
                    ).float().cpu()
                    dino_raw = {}
                    for method in args.methods:
                        combined = combine_intra_layers(
                            [lm[j] for lm in dino_layers[method]]
                        )  # [h, w]
                        dino_raw[method] = resize_maps(
                            combined.unsqueeze(0), image_size
                        )[0].cpu()

                    collected.append({"clip": clip_raw, "dino": dino_raw, "label": label})
                    masks.append(gt)
                    labels.append(label)
                del images, clip_layers, feats, dino_layers

            # ---- standardization regimes (both label-free) ----
            clip_pz = [robust_z(c["clip"]) for c in collected]
            clip_bz = batch_z([c["clip"] for c in collected])
            dino_pz = {m: [robust_z(c["dino"][m]) for c in collected] for m in args.methods}
            dino_bz = {m: batch_z([c["dino"][m] for c in collected]) for m in args.methods}

            variant_maps = {name: [] for name in variant_names}
            variant_scores = {name: [] for name in variant_names}
            diag = {"corr": [], "top1_iou": [], "dino_recall": [], "clip_recall": [],
                    "union_recall": [], "dino_rescue": [], "clip_rescue": [],
                    "overlap": [], "w_gate": []}

            for i in range(len(collected)):
                z_c_pz, z_c_bz = clip_pz[i], clip_bz[i]
                zd_pz, zd_bz = dino_pz[m0][i], dino_bz[m0][i]

                overlap_bz = per_image_overlap(zd_bz, z_c_bz)
                w_bz = gate_weight(overlap_bz, args.gate_slope, args.gate_offset,
                                   args.gate_lo, args.gate_hi)
                overlap_pz = per_image_overlap(zd_pz, z_c_pz)
                w_pz = gate_weight(overlap_pz, args.gate_slope, args.gate_offset,
                                   args.gate_lo, args.gate_hi)
                agree_bz = torch.sigmoid((zd_bz - 1.0) / 0.5)

                maps_this = {
                    "clip_raw": collected[i]["clip"],
                    "clip_pz": z_c_pz,
                    "clip_bz": z_c_bz,
                    "pz_w0.5": 0.5 * z_c_pz + 0.5 * zd_pz,
                    "pz_gate_reliab": w_pz * z_c_pz + (1.0 - w_pz) * zd_pz,
                    "pz_route": route_map(zd_pz, z_c_pz),
                    "bz_w0.25": 0.25 * z_c_bz + 0.75 * zd_bz,
                    "bz_w0.5": 0.5 * z_c_bz + 0.5 * zd_bz,
                    "bz_w0.75": 0.75 * z_c_bz + 0.25 * zd_bz,
                    "bz_union_max": torch.maximum(zd_bz, z_c_bz),
                    "bz_sum": zd_bz + z_c_bz,
                    "bz_gate_agree": zd_bz + 0.5 * z_c_bz * agree_bz,
                    "bz_gate_reliab": w_bz * z_c_bz + (1.0 - w_bz) * zd_bz,
                    "bz_route": route_map(zd_bz, z_c_bz),
                }
                for m in args.methods:
                    maps_this[f"dino_{m}_pz"] = dino_pz[m][i]
                    maps_this[f"dino_{m}_bz"] = dino_bz[m][i]

                for name in variant_names:
                    m = maps_this[name].float()
                    variant_maps[name].append(m)
                    variant_scores[name].append(
                        float(reduce_anomaly_map(m, mode="topk_mean", topk_ratio=0.01))
                    )

                # diagnostics on batch-standardized maps (cross-image comparable)
                diag["corr"].append(pearson(z_c_bz, zd_bz))
                tc = top_ratio_mask(z_c_bz, 0.01)
                td = top_ratio_mask(zd_bz, 0.01)
                diag["top1_iou"].append(float((td & tc).sum()) / max(float((td | tc).sum()), 1.0))
                diag["overlap"].append(overlap_bz)
                diag["w_gate"].append(w_bz)
                label = collected[i]["label"]
                gt = masks[i]
                if label == 1 and gt.any():
                    gf = torch.from_numpy(gt).flatten()
                    d_pos, c_pos = td[gf], tc[gf]
                    diag["dino_recall"].append(float(d_pos.float().mean()))
                    diag["clip_recall"].append(float(c_pos.float().mean()))
                    diag["union_recall"].append(float((d_pos | c_pos).float().mean()))
                    diag["dino_rescue"].append(float(((~c_pos) & d_pos).float().mean()))
                    diag["clip_rescue"].append(float((c_pos & (~d_pos)).float().mean()))

            masks_np = np.stack(masks)
            rows = OrderedDict()
            for name in variant_names:
                rows[name] = class_metrics(
                    [x.numpy() for x in variant_maps[name]],
                    masks_np, labels, variant_scores[name],
                    do_aupro=name in aupro_variants,
                    max_pro_step=args.max_pro_step,
                )
            per_class[cls] = rows
            diag_rows.append({"class": cls, "n": len(test_idx),
                              **{k: mean(v) for k, v in diag.items()}})
            logger.info("  %s: %s", cls, json.dumps(
                {k: {kk: (round(vv, 2) if vv is not None else None) for kk, vv in v.items()}
                 for k, v in rows.items()}
            ))

            del collected
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = OrderedDict()
    for name in variant_names:
        summary[name] = {
            key: mean([per_class[c][name][key] for c in per_class])
            for key in ["pixel_auroc", "pixel_f1", "pixel_ap", "pixel_aupro",
                        "sample_auroc", "sample_f1", "sample_ap"]
        }

    from tabulate import tabulate
    table = []
    for name, m in summary.items():
        f = lambda v: "-" if v is None else f"{v:.1f}"
        table.append([name, f(m["pixel_auroc"]), f(m["pixel_f1"]), f(m["pixel_ap"]),
                      f(m["pixel_aupro"]), f(m["sample_auroc"]), f(m["sample_f1"]),
                      f(m["sample_ap"])])
    logger.info("\n%s", tabulate(
        table,
        headers=["Variant", "px-AUROC", "px-F1", "px-AP", "px-AUPRO",
                 "smp-AUROC", "smp-F1", "smp-AP"],
        tablefmt="pipe",
    ))

    diag_mean = {k: mean([r[k] for r in diag_rows])
                 for k in ["corr", "top1_iou", "overlap", "w_gate", "dino_recall",
                           "clip_recall", "union_recall", "dino_rescue", "clip_rescue"]}
    logger.info("Diagnostics mean: corr=%+.3f top1-IoU=%.3f overlap=%.3f w_gate=%.3f "
                "DINO-recall=%.3f CLIP-recall=%.3f union-recall=%.3f "
                "DINO-rescue=%.3f CLIP-rescue=%.3f",
                diag_mean["corr"], diag_mean["top1_iou"], diag_mean["overlap"],
                diag_mean["w_gate"], diag_mean["dino_recall"], diag_mean["clip_recall"],
                diag_mean["union_recall"], diag_mean["dino_rescue"],
                diag_mean["clip_rescue"])

    out = {
        "config": vars(args),
        "setting": "pure zero-shot: no target-domain normal images, no training, "
                   "no labels for scoring/thresholds; masks/labels only for metrics",
        "standardization": {"pz": "per-image median/MAD (inductive)",
                            "bz": "test-class pooled median/MAD (transductive, label-free)"},
        "summary": summary,
        "per_class": per_class,
        "diagnostics_per_class": diag_rows,
        "diagnostics_mean": diag_mean,
    }
    with open(os.path.join(save_dir, "results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    logger.info("Saved %s", os.path.join(save_dir, "results.json"))


if __name__ == "__main__":
    main()
