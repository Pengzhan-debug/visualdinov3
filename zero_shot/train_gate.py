"""Stage-3 training: cross-boundary propagation gate.

Only the edge-gate MLP is trained (``zero_shot.gate.EdgeGateMLP``).  The base
score map ``Z`` is either Z0 (A2) or Z1 from a Stage-2 head (B2); the graph
``a_ij`` and every backbone stay fixed.  Supervised by focal+dice on the final
propagated map plus a BCE on source-mask edge labels.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from utils.transforms import get_transform
from zero_shot.correction import LocalCorrectionHead, focal_dice_loss
from zero_shot.gate import (EdgeGateMLP, edge_features, edge_labels, gate_bce,
                            mask_to_grid)
from zero_shot.graph import build_edges, propagate
from zero_shot.metrics import pixel_metrics
from zero_shot.manifest import ManifestDataset, build_source_manifest, load_manifest
from zero_shot.scorer import CLIPScorer


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--head_ckpt', default=None, help='Stage-2 head for B2; omit for A2 (Z0)')
    p.add_argument('--source_root', default='/media/lenovo/sda7/pz/data/visa')
    p.add_argument('--manifest', default='zero_shot/manifests/source.json')
    p.add_argument('--z0_mode', default='sum', choices=['sum', 'consistency'])
    p.add_argument('--alpha', type=float, default=0.3)
    p.add_argument('--edge_bce_weight', type=float, default=0.2)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--max_train', type=int, default=2000)
    p.add_argument('--val_limit', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', required=True)
    return p.parse_args()


def _mask_of(item, size):
    m = item['img_mask']
    if torch.is_tensor(m):
        m = m.squeeze().numpy()
    else:
        m = np.zeros((size, size), np.float32)
    return (m > 0.5).astype(np.float32)


def _base_map(scorer, head, dino, image, z0_mode, device, size):
    out = scorer.predict(image, z0_mode=z0_mode)
    feats = dino.extract(image)
    if head is None:
        return out['map'], out['grids'], feats
    delta = head(out['grids'], feats, head.dino_layers, size)[0, 0].cpu()
    return out['map'] + delta, out['grids'], feats


def main():
    a = _parse()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)

    if not os.path.exists(a.manifest):
        build_source_manifest(a.source_root, a.manifest, seed=a.seed)
    manifest = load_manifest(a.manifest)
    root = manifest['root']

    scorer = CLIPScorer(a.checkpoint, device=a.device)
    from zero_shot.dino_extractor import DINOExtractor
    dino = DINOExtractor(layers=scorer.features_list, device=a.device)
    size = scorer.image_size
    preprocess, target_transform = get_transform(SimpleNamespace(image_size=size), mask_nearest=True)
    train_ds = ManifestDataset(root, manifest['train'], preprocess, target_transform)
    val_ds = ManifestDataset(root, manifest['val'], preprocess, target_transform)

    head = None
    if a.head_ckpt:
        ck = torch.load(a.head_ckpt, map_location=dev)
        cfg = ck['config']
        head = LocalCorrectionHead(clip_dim=cfg['clip_dim'], layers=cfg['layers'],
                                   proj_dim=cfg['proj_dim'], hidden=cfg['hidden']).to(dev)
        head.load_state_dict(ck['state_dict'])
        head.dino_layers = cfg['dino_layers']
        head.eval()
        for p in head.parameters():
            p.requires_grad = False

    # Determine feature count from one sample.
    s0 = train_ds[0]['img'].unsqueeze(0)
    _, _, feat0 = _base_map(scorer, head, dino, s0, a.z0_mode, dev, size)
    if feat0 is None:
        feat0 = dino.extract(s0)
    fdim = len(scorer.features_list) + 2  # per-layer sim + dist + |zdiff|
    gate = EdgeGateMLP(in_dim=fdim, hidden=a.hidden).to(dev)
    opt = torch.optim.AdamW(gate.parameters(), lr=a.lr)
    print(f'gate params: {sum(p.numel() for p in gate.parameters()):,}, edge feat dim {fdim}')

    def one(item, train=True):
        z, _, feats = _base_map(scorer, head, dino, item['img'].unsqueeze(0), a.z0_mode, dev, size)
        idx, aff, grid = build_edges(feats[-1], k=8, window=5)
        h, w = grid
        z_grid = F.interpolate(z.float()[None, None].to(dev), size=(h, w),
                               mode='bilinear', align_corners=False)[0, 0].reshape(-1)
        ef = edge_features(feats, scorer.features_list, idx, z_grid, grid)
        g = gate(ef)
        prop = propagate(z_grid, idx, aff, alpha=a.alpha, gate=g).view(1, 1, h, w)
        final = F.interpolate(prop, size=(size, size), mode='bilinear', align_corners=False)
        mask = torch.from_numpy(_mask_of(item, size)).to(dev)[None, None]
        loss_map = focal_dice_loss(final, mask)
        mgrid = mask_to_grid(mask[0, 0], grid)
        label = edge_labels(mgrid, idx)
        loss_edge = gate_bce(g, label)
        return loss_map + a.edge_bce_weight * loss_edge, final.detach()[0, 0].cpu(), mask

    def validate(limit):
        maps, masks = [], []
        idxs = list(range(len(val_ds)))
        if limit > 0:
            random.Random(0).shuffle(idxs)
            idxs = idxs[:limit]
        for i in idxs:
            it = val_ds[i]
            with torch.no_grad():
                _, fm, _ = one(it, train=False)
            maps.append(fm.numpy())
            masks.append(_mask_of(it, size) > 0.5)
        return pixel_metrics(np.stack(masks), np.stack(maps))

    best = -1.0
    for ep in range(a.epochs):
        an = [e for e in manifest['train'] if int(e['anomaly']) != 0]
        no = [e for e in manifest['train'] if int(e['anomaly']) == 0]
        random.shuffle(no)
        n = min(len(an), a.max_train // 2) if a.max_train > 0 else len(an)
        sel = an[:n] + no[:n]
        random.shuffle(sel)
        t0, run = time.time(), 0.0
        gate.train()
        for k, e in enumerate(sel):
            item = ManifestDataset(root, [e], preprocess, target_transform)[0]
            loss, _, _ = one(item)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss.item())
            if (k + 1) % 100 == 0:
                print(f'  ep{ep+1} {k+1}/{len(sel)} loss {run/100:.4f} ({(time.time()-t0)/(k+1):.2f}s/img)')
                run = 0.0
        vm = validate(a.val_limit)
        print(f"EPOCH {ep+1}: val px {vm['auroc']*100:.1f}/{vm['f1']*100:.1f}/"
              f"{vm['ap']*100:.1f}/{vm['aupro']*100:.1f}")
        if vm['ap'] > best:
            best = vm['ap']
            torch.save({'state_dict': gate.state_dict(),
                        'config': {'in_dim': fdim, 'hidden': a.hidden, 'alpha': a.alpha,
                                   'z0_mode': a.z0_mode, 'head_ckpt': a.head_ckpt}},
                       os.path.join(a.out, 'gate_best.pth'))
            print(f'  saved best (AP {best*100:.1f})')

    with open(os.path.join(a.out, 'train_config.json'), 'w') as f:
        json.dump(vars(a), f, indent=1)


if __name__ == '__main__':
    main()
