"""Stage-2 training: DINOv3 local correction head (Z1 = Z0 + delta).

The CLIP scorer and DINOv3 backbone stay frozen; only the projection + local
head (``zero_shot.correction.LocalCorrectionHead``) is trained on the source
domain using pixel masks.  Loss = weighted focal + dice on Z1, with hard-pixel
weights (3x) on mask pixels Z0 misses and background pixels Z0 over-fires.

This script builds the source manifest on first use (see ``zero_shot.manifest``)
and selects the best head by source-val pixel AP.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from utils.transforms import get_transform
from zero_shot.correction import LocalCorrectionHead, focal_dice_loss
from zero_shot.metrics import pixel_metrics
from zero_shot.manifest import ManifestDataset, build_source_manifest, load_manifest
from zero_shot.scorer import CLIPScorer


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--source_root', default='/media/lenovo/sda7/pz/data/visa')
    p.add_argument('--manifest', default='zero_shot/manifests/source.json')
    p.add_argument('--rebuild_manifest', action='store_true')
    p.add_argument('--z0_mode', default='sum', choices=['sum', 'consistency'])
    p.add_argument('--layers', nargs='*', type=int, default=[12, 18])
    p.add_argument('--proj_dim', type=int, default=128)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--hard_weight', type=float, default=3.0)
    p.add_argument('--hard_pct', type=float, default=0.99, help='normal pixel quantile for CLIP threshold')
    p.add_argument('--max_train', type=int, default=2000, help='cap per epoch')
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


def _select_epoch(entries, rng, max_train):
    """All anomaly entries + equal-count random normals, capped at max_train."""
    an = [e for e in entries if int(e['anomaly']) != 0]
    no = [e for e in entries if int(e['anomaly']) == 0]
    n = min(len(an), max_train // 2) if max_train > 0 else len(an)
    rng.shuffle(no)
    chosen = an[:n] + no[:n]
    rng.shuffle(chosen)
    return chosen


def _choose_threshold(scorer, normal_ds, n=80, z0_mode='sum', q=0.99):
    """Per-pixel CLIP threshold from *normal* source images only."""
    vals = []
    for i in range(min(n, len(normal_ds))):
        out = scorer.predict(normal_ds[i]['img'].unsqueeze(0), z0_mode=z0_mode)
        vals.append(out['map'].reshape(-1).numpy())
    return float(np.quantile(np.concatenate(vals), q))


@torch.no_grad()
def evaluate(scorer, head, dino, ds, dino_layers, z0_mode, device, size, limit=0):
    maps, masks = [], []
    idxs = list(range(len(ds)))
    if limit > 0:
        import random
        random.Random(0).shuffle(idxs)
        idxs = idxs[:limit]
    for i in idxs:
        item = ds[i]
        out = scorer.predict(item['img'].unsqueeze(0), z0_mode=z0_mode)
        z0 = out['map']
        feats = dino.extract(item['img'].unsqueeze(0))
        delta = head({k: v for k, v in out['grids'].items()}, feats,
                     dino_layers, size)[0, 0].cpu()
        maps.append((z0 + delta).numpy())
        masks.append(_mask_of(item, size) > 0.5)
    return pixel_metrics(np.stack(masks), np.stack(maps))


def main():
    a = _parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    import random
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)

    if a.rebuild_manifest or not os.path.exists(a.manifest):
        build_source_manifest(a.source_root, a.manifest, seed=a.seed)
    manifest = load_manifest(a.manifest)
    root = manifest['root']

    scorer = CLIPScorer(a.checkpoint, device=a.device)
    from zero_shot.dino_extractor import DINOExtractor
    dino = DINOExtractor(layers=scorer.features_list, device=a.device)
    size = scorer.image_size
    targs = SimpleNamespace(image_size=size)
    preprocess, target_transform = get_transform(targs, mask_nearest=True)

    train_ds = ManifestDataset(root, manifest['train'], preprocess, target_transform)
    val_ds = ManifestDataset(root, manifest['val'], preprocess, target_transform)

    normals = [e for e in manifest['train'] if int(e['anomaly']) == 0]
    normal_ds = ManifestDataset(root, normals, preprocess, target_transform)
    thr = _choose_threshold(scorer, normal_ds, z0_mode=a.z0_mode, q=a.hard_pct)
    print(f'hard-example CLIP threshold (q{a.hard_pct}): {thr:.4f}')

    head = LocalCorrectionHead(clip_dim=scorer.feature_dim, layers=a.layers,
                               proj_dim=a.proj_dim, hidden=a.hidden).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    n_par = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f'trainable head params: {n_par:,}')

    vm0 = evaluate(scorer, head, dino, val_ds, a.layers, a.z0_mode, dev, size, a.val_limit)
    print(f'INIT (Z0): val px {vm0["auroc"]*100:.1f}/{vm0["f1"]*100:.1f}/'
          f'{vm0["ap"]*100:.1f}/{vm0["aupro"]*100:.1f}')
    best = vm0['ap']
    torch.save({'state_dict': head.state_dict(),
                'config': {'layers': a.layers, 'proj_dim': a.proj_dim,
                           'hidden': a.hidden, 'clip_dim': scorer.feature_dim,
                           'dino_layers': scorer.features_list,
                           'z0_mode': a.z0_mode, 'threshold': thr}},
               os.path.join(a.out, 'head_best.pth'))

    for ep in range(a.epochs):
        head.train()
        sel = _select_epoch(manifest['train'], rng, a.max_train)
        t0 = time.time()
        run = 0.0
        for k, e in enumerate(sel):
            ds = ManifestDataset(root, [e], preprocess, target_transform)
            item = ds[0]
            out = scorer.predict(item['img'].unsqueeze(0), z0_mode=a.z0_mode)
            z0 = out['map'].to(dev)
            mask = torch.from_numpy(_mask_of(item, size)).to(dev)[None, None]
            feats = dino.extract(item['img'].unsqueeze(0))
            delta = head({kk: v for kk, v in out['grids'].items()}, feats, a.layers, size)
            z1 = (z0 + delta[0, 0])[None, None]

            w = torch.ones_like(z1)
            hard_in = (mask > 0.5) & (z0[None, None] < thr)
            hard_out = (mask < 0.5) & (z0[None, None] > thr)
            w[hard_in | hard_out] = a.hard_weight
            loss = focal_dice_loss(z1, mask, w)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss.item())
            if (k + 1) % 100 == 0:
                print(f'  ep{ep+1} {k+1}/{len(sel)} loss {run/100:.4f} '
                      f'({(time.time()-t0)/(k+1):.2f}s/img)')
                run = 0.0
        vm = evaluate(scorer, head, dino, val_ds, a.layers, a.z0_mode, dev, size, a.val_limit)
        score = vm['ap']
        print(f'EPOCH {ep+1}: val px {vm["auroc"]*100:.1f}/{vm["f1"]*100:.1f}/'
              f'{vm["ap"]*100:.1f}/{vm["aupro"]*100:.1f}  (select AP)')
        if score > best:
            best = score
            torch.save({'state_dict': head.state_dict(),
                        'config': {'layers': a.layers, 'proj_dim': a.proj_dim,
                                   'hidden': a.hidden, 'clip_dim': scorer.feature_dim,
                                   'dino_layers': scorer.features_list,
                                   'z0_mode': a.z0_mode, 'threshold': thr}},
                       os.path.join(a.out, 'head_best.pth'))
            print(f'  saved best (AP {best*100:.1f})')
        head.train()

    with open(os.path.join(a.out, 'train_config.json'), 'w') as f:
        json.dump(vars(a), f, indent=1)


if __name__ == '__main__':
    main()
