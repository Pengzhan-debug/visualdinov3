"""Transductive zero-shot probe: the *test stream itself* as the normal reference.

Question this answers
---------------------
The unlabeled-normal-memory branch works (MVTec px-AUROC 98.6), but it needs
target-domain *normal images* -> few-shot, not zero-shot.  The reference-free
intra-image structural score (utils/dino_zeroshot.py) needs nothing but is much
weaker (px-AUROC ~85).  Is there a middle ground?

Yes, if the test images can serve as their own reference: build a DINOv3 patch
memory from the test images *of the class being scored*, and score each image
against the memory with itself removed (leave-one-image-out).  No target normal
image, no label, no training -- only the unlabeled test stream.  This is
transductive (it assumes the test class is mostly normal), not inductive.

Safety against defect contamination: before adding an image's patches to the
memory, drop its top-``trim`` fraction of *intra-image rare* patches (the ones
an intra-image structural score already flags) so defects do not pollute the
bank.  Without trimming the bank is a straight upper-bound reference.

Regimes compared per class (all label-free; masks/labels only for metrics):
  clip_raw                  frozen CLIP anomaly map (existing checkpoint)
  intra_selfknn             reference-free intra-image score (no bank)
  bank_all                  bank = all other test images, no trimming
  bank_trim{q}              bank trimmed of top-q% rare patches per donor
  fus_<regime>_w{w}         clip / bank linear z-score fusion
  fus_<regime>_gate         per-pixel agreement gate on top of the bank score

Standardization is the class-pooled global affine (batch z): pooled pixel
ranking is preserved exactly, and -- unlike per-image z -- image-level scores
stay comparable across images.

Usage:
    python probe_test_bank.py --test_data_path .../mvtec --test_dataset mvtec \
        --checkpoint_path experiment/train_visa_split_stage3_6/final_model.pth \
        --trims 10 20 --k 3 --save_dir experiment/test_bank_probe/mvtec
"""

from __future__ import annotations

import argparse
import json
import os
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from dataset import Dataset
from evaluate_dual_branch import class_metrics, mean, set_seed
from utils.clip_branch import compute_clip_maps, consistency_fusion, load_clip_branch
from utils.dino_memory import DINOv3PatchFeatures, resize_maps
from utils.logger import get_logger
from utils.scoring import reduce_anomaly_map
from utils.transforms import get_transform


# ---------------------------------------------------------------------------
# feature pass (once per class)
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_class(test_ds, idx, extractor, clip_branch, device, batch_size, image_size):
    """Return per-layer DINO patches, CLIP maps, masks and labels for one class."""
    dino_feats = None  # list over layers of list of [P, C] fp16 cpu
    clip_maps, masks, labels = [], [], []
    for start in range(0, len(idx), batch_size):
        chunk = idx[start:start + batch_size]
        items = [test_ds[i] for i in chunk]
        images = torch.stack([it["img"] for it in items]).to(device)

        clip_layers, _ = compute_clip_maps(clip_branch, images)
        feats = extractor(images)  # list over layers of [B, C, h, w]

        if dino_feats is None:
            dino_feats = [[] for _ in feats]
        for li, fmap in enumerate(feats):
            b, c, hh, ww = fmap.shape
            patches = fmap.permute(0, 2, 3, 1).reshape(b, hh * ww, c)
            for j in range(b):
                dino_feats[li].append(patches[j].half().cpu())

        for j, item in enumerate(items):
            cmap = consistency_fusion([m[j] for m in clip_layers]).float().cpu()
            clip_maps.append(
                resize_maps(cmap.unsqueeze(0), image_size)[0].half().cpu()
            )
            gt = item["img_mask"]
            gt = gt.squeeze(0).squeeze(0) if gt.dim() == 3 else gt.squeeze(0)
            masks.append((gt > 0.5).cpu().numpy().astype(bool))
            labels.append(int(item["anomaly"]))
        del images, clip_layers, feats
    return dino_feats, clip_maps, masks, labels


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def _norm(x):
    return F.normalize(x.float(), dim=-1, eps=1e-8)


def intra_score(per_img_patches):
    """Reference-free intra-image self-kNN: list over layers of [Nimg, h, w]."""
    maps = []
    for layer in per_img_patches:  # list over images of [P, C]
        batch = []
        for p in layer:
            f = _norm(p)
            sim = f @ f.t()
            sim.fill_diagonal_(-1e4)
            k = min(3, sim.shape[0] - 1)
            s = 1.0 - sim.topk(k, dim=1).values.mean(dim=1)
            batch.append(s)
        maps.append(torch.stack(batch, dim=0))
    return maps


def intra_rarity(per_img_patches):
    """Per-patch intra-image rarity, used only to choose which patches to trim."""
    out = []
    for layer in per_img_patches:
        batch = []
        for p in layer:
            f = _norm(p)
            batch.append(1.0 - (f @ f.t()).mean(dim=1))
        out.append(torch.stack(batch, dim=0))
    return out


@torch.no_grad()
def bank_score(per_img_patches, trim=0.0, k=3, max_bank=600_000,
               q_chunk=8, b_chunk=8000, device="cuda:0"):
    """Leave-one-image-out kNN against a bank built from the class's test images.

    ``trim`` > 0 drops, per donor image, the top-``trim`` fraction of intra-image
    rare patches before adding them to the bank (defect suppression).
    Returns list over layers of [Nimg, P] scores (1 - mean top-k cosine).
    """
    maps = []
    if trim > 0:
        rare = intra_rarity(per_img_patches)
    else:
        rare = None

    for li, layer in enumerate(per_img_patches):
        n_img = len(layer)
        P = layer[0].shape[0]
        C = layer[0].shape[1]

        # donor patches kept per image
        keep = []
        for i in range(n_img):
            if trim > 0:
                thr = torch.quantile(rare[li][i].float(), 1.0 - trim)
                keep.append((rare[li][i] <= thr).nonzero(as_tuple=True)[0])
            else:
                keep.append(torch.arange(P))

        # gather bank (optionally subsample uniformly)
        counts = [int(kk.numel()) for kk in keep]
        total = int(sum(counts))
        if total > max_bank:
            # keep a proportional random subset of each donor
            rng = torch.Generator().manual_seed(0)
            ratios = max_bank / total
            keep = [
                kk[torch.randperm(kk.numel(), generator=rng)[: max(1, int(c * ratios))]]
                for kk, c in zip(keep, counts)
            ]
            counts = [int(kk.numel()) for kk in keep]
        bank = torch.empty(sum(counts), C, dtype=torch.float16)
        offs = [0]
        pos = 0
        for i, kk in enumerate(keep):
            sel = layer[i][kk]
            bank[pos:pos + counts[i]] = sel
            pos += counts[i]
            offs.append(pos)

        # per-image column ranges in the bank (to exclude self)
        img_start = torch.tensor(offs[:-1])
        img_end = torch.tensor(offs[1:])

        bank = bank.to(device).float()
        bank_n = _norm(bank)

        scores = torch.empty(n_img, P, dtype=torch.float32)
        for qs in range(0, n_img, q_chunk):
            qe = min(qs + q_chunk, n_img)
            q = torch.stack([layer[i] for i in range(qs, qe)], 0).to(device).float()
            bq = qe - qs
            qf = _norm(q.reshape(bq * P, C))

            top = torch.full((bq * P, k), -2.0, device=device)
            for bs in range(0, bank_n.shape[0], b_chunk):
                be = min(bs + b_chunk, bank_n.shape[0])
                sim = qf @ bank_n[bs:be].t()  # [bq*P, chunk]
                # mask self-image block per query row
                for qi in range(bq):
                    gi = qs + qi
                    lo, hi = int(img_start[gi]), int(img_end[gi])
                    a, b = max(lo, bs), min(hi, be)
                    if a < b:
                        sim[qi * P:(qi + 1) * P, a - bs:b - bs] = -2.0
                top = torch.cat([top, sim], dim=1).topk(k, dim=1).values
            sc = 1.0 - top.mean(dim=1)
            scores[qs:qe] = sc.view(bq, P).cpu()

        maps.append(scores)
        del bank, bank_n
        torch.cuda.empty_cache()
    return maps


def _grid_side(P):
    return int(round(P ** 0.5))


def pool_degree(per_img_patches, d):
    """LNAMD-style multi-degree pooling (MuSc): average-pool the patch grid by d."""
    if d == 1:
        return per_img_patches
    out = []
    for layer in per_img_patches:
        s = _grid_side(layer[0].shape[0])
        pooled = []
        for p in layer:
            C = p.shape[1]
            m = p.float().view(s, s, C).permute(2, 0, 1).unsqueeze(0)
            m = F.avg_pool2d(m, d, d, ceil_mode=True)
            pooled.append(m[0].permute(1, 2, 0).reshape(-1, C).half())
        out.append(pooled)
    return out


def merge_degrees(deg_scores, base_side):
    """Average per-degree [Nimg, P_d] score maps after resizing to base_side^2."""
    acc = {}
    for sc in deg_scores:  # each [Nimg, P_d]
        n, P = sc.shape
        s = _grid_side(P)
        m = sc.view(n, 1, s, s)
        if s != base_side:
            m = F.interpolate(m, size=(base_side, base_side), mode="bilinear",
                              align_corners=False)
        acc.setdefault("t", []).append(m.squeeze(1).view(n, -1))
    return torch.stack(acc["t"], 0).mean(0)


def combine_layers(layer_maps):
    """Per-layer robust z, averaged over layers -> list over images of [h, w]."""
    z = []
    for m in layer_maps:
        med = m.median(dim=1, keepdim=True).values
        mad = (m - med).abs().median(dim=1, keepdim=True).values.clamp_min(1e-6)
        z.append((m - med) / (1.4826 * mad))
    return torch.stack(z, 0).mean(0)


def batch_z(tensors):
    allpix = torch.cat([t.flatten().float() for t in tensors])
    med = allpix.median()
    mad = (allpix - med).abs().median().clamp_min(1e-6)
    return [(t.float() - med) / (1.4826 * mad) for t in tensors]


def to_image_maps(combined, image_size):
    """``[Nimg, P]`` (P = h*w, square grid) -> list of [image_size, image_size]."""
    n, P = combined.shape
    s = int(round(P ** 0.5))
    out = resize_maps(combined.view(n, s, s).float(), image_size)
    return [out[i] for i in range(out.shape[0])]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser("Transductive test-stream bank probe")
    p.add_argument("--checkpoint_path", type=str,
                   default="experiment/train_visa_split_stage3_6/final_model.pth")
    p.add_argument("--test_data_path", type=str, default="/media/lenovo/sda7/pz/data/mvtec")
    p.add_argument("--test_dataset", type=str, default="mvtec")
    p.add_argument("--trims", type=float, nargs="+", default=[10.0, 20.0],
                   help="percent of rare patches to drop per donor image")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--bank_k1", action="store_true",
                   help="also score with k=1 (MuSc-style minimum distance)")
    p.add_argument("--degrees", type=int, nargs="+", default=[1],
                   help="LNAMD multi-degree pooling, e.g. 1 3 5 (needs >1 to enable)")
    p.add_argument("--max_bank", type=int, default=600_000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--classes", type=str, nargs="+", default=None)
    p.add_argument("--limit_per_class", type=int, default=0)
    p.add_argument("--max_pro_step", type=int, default=30)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_dir", type=str, default=None)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    save_dir = args.save_dir or os.path.join("experiment", "test_bank_probe",
                                             args.test_dataset)
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(save_dir)

    clip_branch = load_clip_branch(args.checkpoint_path, device)
    image_size = clip_branch["image_size"]

    class _A:
        pass
    targs = _A()
    targs.image_size = image_size
    preprocess, target_transform = get_transform(targs)
    test_ds = Dataset(args.test_data_path, preprocess, target_transform,
                      dataset_name=args.test_dataset, mode="test")
    groups = OrderedDict()
    for i, d in enumerate(test_ds.data_all):
        groups.setdefault(d["cls_name"], []).append(i)

    extractor = DINOv3PatchFeatures(
        layers=clip_branch["features_list"], device=args.device
    ).eval()

    trims = [float(t) / 100.0 for t in args.trims]
    trim_names = [f"bank_trim{int(t * 100)}" for t in trims]
    bank_names = (["bank_all"] + (["bank_k1"] if args.bank_k1 else [])
                  + (["bank_multi"] if len(args.degrees) > 1 else []) + trim_names)
    variants = (["clip_raw", "intra_selfknn"] + bank_names
                + [f"fus_{n}_w0.5" for n in bank_names]
                + [f"fus_{n}_w0.75" for n in bank_names]
                + [f"fus_{n}_gate" for n in bank_names])
    aupro_variants = {"clip_raw", "bank_all"}
    if trim_names:
        aupro_variants.add(trim_names[0])

    per_class = OrderedDict()
    with torch.no_grad():
        for cls, idx in groups.items():
            if args.classes and cls not in args.classes:
                continue
            if args.limit_per_class > 0:
                norm = [i for i in idx if int(test_ds.data_all[i]["anomaly"]) == 0]
                anom = [i for i in idx if int(test_ds.data_all[i]["anomaly"]) == 1]
                half = max(1, args.limit_per_class // 2)
                idx = norm[:half] + anom[:half]
            logger.info("=== %s | test %d ===", cls, len(idx))

            dino_feats, clip_maps, masks, labels = extract_class(
                test_ds, idx, extractor, clip_branch, device, args.batch_size, image_size
            )
            n_img = len(clip_maps)
            if n_img < 4:
                logger.info("  skip %s: too few images for a bank", cls)
                continue

            clip_raw = [m.float() for m in clip_maps]
            intra = to_image_maps(combine_layers(intra_score(dino_feats)), image_size)

            bank_maps = {"bank_all": to_image_maps(
                combine_layers(bank_score(dino_feats, 0.0, args.k, args.max_bank,
                                          device=args.device)), image_size)}
            if args.bank_k1:
                # MuSc uses the single most similar patch (minimum distance)
                bank_maps["bank_k1"] = to_image_maps(
                    combine_layers(bank_score(dino_feats, 0.0, 1, args.max_bank,
                                              device=args.device)), image_size)
            if len(args.degrees) > 1:
                base_side = _grid_side(dino_feats[0][0].shape[0])
                deg_scores = []
                for d in args.degrees:
                    deg_scores.append(combine_layers(
                        bank_score(pool_degree(dino_feats, d), 0.0, args.k,
                                   args.max_bank, device=args.device)))
                bank_maps["bank_multi"] = to_image_maps(
                    merge_degrees(deg_scores, base_side), image_size)
            for t, n in zip(trims, trim_names):
                bank_maps[n] = to_image_maps(
                    combine_layers(bank_score(dino_feats, t, args.k, args.max_bank,
                                              device=args.device)), image_size)

            # global-affine standardization over the class (label-free)
            all_raw = {"clip_raw": clip_raw, "intra_selfknn": intra, **bank_maps}
            norm_maps = {k: batch_z(v) for k, v in all_raw.items()}

            maps = {k: norm_maps[k] for k in all_raw}
            for n in bank_names:
                zb, zc = norm_maps[n], norm_maps["clip_raw"]
                maps[f"fus_{n}_w0.5"] = [0.5 * c + 0.5 * b for c, b in zip(zc, zb)]
                maps[f"fus_{n}_w0.75"] = [0.75 * c + 0.25 * b for c, b in zip(zc, zb)]
                maps[f"fus_{n}_gate"] = [
                    b + 0.25 * c * torch.sigmoid((b - 1.0) / 0.5)
                    for c, b in zip(zc, zb)
                ]

            masks_np = np.stack(masks)
            rows = OrderedDict()
            for name in variants:
                if name not in maps:
                    continue
                scores = [float(reduce_anomaly_map(m, mode="topk_mean", topk_ratio=0.01))
                          for m in maps[name]]
                rows[name] = class_metrics(
                    [m.numpy() for m in maps[name]], masks_np, labels, scores,
                    do_aupro=name in aupro_variants,
                    max_pro_step=args.max_pro_step,
                )
            per_class[cls] = rows
            logger.info("  %s: %s", cls, json.dumps(
                {k: round(v["pixel_ap"], 2) for k, v in rows.items()}))

            del dino_feats, clip_maps, clip_raw, intra, bank_maps, norm_maps, maps
            torch.cuda.empty_cache()

    summary = OrderedDict()
    for name in variants:
        ks = [c for c in per_class if name in per_class[c]]
        if not ks:
            continue
        summary[name] = {
            key: mean([per_class[c][name][key] for c in ks])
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

    out = {"config": vars(args), "summary": summary, "per_class": per_class}
    with open(os.path.join(save_dir, "results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    logger.info("Saved %s", os.path.join(save_dir, "results.json"))


if __name__ == "__main__":
    main()
