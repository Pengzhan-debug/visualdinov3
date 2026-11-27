"""Dense test-stream patch bank (pixel-level MuSc) for strict zero-shot AD.

No external normal images, no labels, no training: the normal reference is the
unlabeled test stream of the class being scored.  Each patch of an image is
compared (cosine) with every patch of the *other* test images of the same class
(leave-one-image-out); normal patches find many close matches, defective ones
do not.  This is the dense counterpart of the image-level mutual scoring already
implemented in ``utils/mutual_scoring_faithful.py``.

Validated offline in ``probe_test_bank.py``: on MVTec (cross-domain, i.e. truly
zero-shot) this pixel branch lifts px-AP 41.5 -> 52.2 over the CLIP map.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def grid_side(P):
    return int(round(P ** 0.5))


def _norm(x):
    return F.normalize(x.float(), dim=-1, eps=1e-8)


def intra_rarity(patches):
    """Per-patch rarity inside its own image (used only to trim donor defects)."""
    out = []
    for p in patches:
        f = _norm(p)
        out.append(1.0 - (f @ f.t()).mean(dim=1))
    return out


@torch.no_grad()
def loo_knn_map(patches, k=3, trim=0.0, max_bank=600_000,
                q_chunk=8, b_chunk=8000, device="cuda:0"):
    """Leave-one-image-out kNN scores for one layer.

    Args:
        patches: list over images of ``[P, C]`` patch features (float or half).
        trim: fraction of intra-image-rare donor patches to drop (0 = keep all;
            validated to be unstable on some classes, keep 0 by default).
    Returns:
        ``[Nimg, P]`` scores, 1 - mean top-k cosine similarity to other images.
    """
    n_img = len(patches)
    P, C = patches[0].shape

    rare = intra_rarity(patches) if trim > 0 else None

    keep = []
    for i in range(n_img):
        if trim > 0:
            thr = torch.quantile(rare[i].float(), 1.0 - trim)
            keep.append((rare[i] <= thr).nonzero(as_tuple=True)[0])
        else:
            keep.append(torch.arange(P))

    counts = [int(kk.numel()) for kk in keep]
    total = int(sum(counts))
    if total > max_bank:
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
        sel = patches[i][kk]
        bank[pos:pos + counts[i]] = sel.half()
        pos += counts[i]
        offs.append(pos)
    img_start = torch.tensor(offs[:-1])
    img_end = torch.tensor(offs[1:])

    bank_n = _norm(bank.to(device))
    scores = torch.empty(n_img, P, dtype=torch.float32)
    for qs in range(0, n_img, q_chunk):
        qe = min(qs + q_chunk, n_img)
        bq = qe - qs
        qf = _norm(torch.stack([patches[i] for i in range(qs, qe)]).to(device).float()
                   .reshape(bq * P, C))
        top = torch.full((bq * P, k), -2.0, device=device)
        for bs in range(0, bank_n.shape[0], b_chunk):
            be = min(bs + b_chunk, bank_n.shape[0])
            sim = qf @ bank_n[bs:be].t()
            for qi in range(bq):
                lo, hi = int(img_start[qs + qi]), int(img_end[qs + qi])
                a, b = max(lo, bs), min(hi, be)
                if a < b:
                    sim[qi * P:(qi + 1) * P, a - bs:b - bs] = -2.0
            top = torch.cat([top, sim], dim=1).topk(k, dim=1).values
        scores[qs:qe] = (1.0 - top.mean(dim=1)).view(bq, P).cpu()
    del bank_n
    return scores


def pool_degree(patches, d):
    """LNAMD-style multi-degree pooling: average-pool the patch grid by ``d``."""
    if d == 1:
        return patches
    s = grid_side(patches[0].shape[0])
    out = []
    for p in patches:
        C = p.shape[1]
        m = p.float().view(s, s, C).permute(2, 0, 1).unsqueeze(0)
        m = F.avg_pool2d(m, d, d, ceil_mode=True)
        out.append(m[0].permute(1, 2, 0).reshape(-1, C).half())
    return out


def combine_layer_scores(layer_scores):
    """Per-layer robust z over the class, averaged over layers -> ``[Nimg, P]``."""
    z = []
    for m in layer_scores:
        med = m.median(dim=1, keepdim=True).values
        mad = (m - med).abs().median(dim=1, keepdim=True).values.clamp_min(1e-6)
        z.append((m - med) / (1.4826 * mad))
    return torch.stack(z, 0).mean(0)


def score_class(patches_per_layer, k=3, trim=0.0, degrees=(1,), device="cuda:0"):
    """Dense bank anomaly scores for a class.

    Args:
        patches_per_layer: list over layers of list over images of ``[P, C]``.
    Returns:
        ``[Nimg, P]`` combined score (higher = more anomalous).
    """
    base = grid_side(patches_per_layer[0][0].shape[0])
    deg_maps = []
    for d in degrees:
        layer_scores = [
            loo_knn_map(pool_degree(layer, d), k=k, trim=trim, device=device)
            for layer in patches_per_layer
        ]
        combined = combine_layer_scores(layer_scores)  # [Nimg, P_d]
        n, Pd = combined.shape
        s = grid_side(Pd)
        m = combined.view(n, 1, s, s)
        if s != base:
            m = F.interpolate(m, size=(base, base), mode="bilinear", align_corners=False)
        deg_maps.append(m.view(n, -1))
    return torch.stack(deg_maps, 0).mean(0)


def batch_z(maps):
    """Class-pooled global affine standardization (a single affine map, so
    pooled pixel ranking is preserved exactly).  Never clamp."""
    allpix = torch.cat([m.flatten().float() for m in maps])
    med = allpix.median()
    mad = (allpix - med).abs().median().clamp_min(1e-6)
    return [(m.float() - med) / (1.4826 * mad) for m in maps]


def maps_from_scores(scores, image_size):
    """``[Nimg, P]`` -> list over images of ``[image_size, image_size]`` maps."""
    n, P = scores.shape
    s = grid_side(P)
    out = F.interpolate(scores.view(n, 1, s, s).float(), size=(image_size, image_size),
                        mode="bilinear", align_corners=False).squeeze(1)
    return [out[i] for i in range(n)]
