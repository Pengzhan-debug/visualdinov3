"""Explicit dataset manifests for the source-supervised protocol.

The legacy ``dataset.Dataset`` always reads a ``meta.json`` ``train``/``test``
key and has no notion of a source train/val split.  Here we materialise explicit
JSON manifests so that each experiment run reads exactly the same image list:

  * ``train`` : source official-train normals + 80% of the re-split source test
  * ``val``   : remaining 20% of the re-split source test (stratified per class
                on normal/anomaly)
  * ``eval``  : target dataset official test split (untouched)

Split seed and ratios are recorded inside the manifest for reproducibility.
"""

from __future__ import annotations

import json
import os
import random

import cv2
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image


def _stratified_split(entries, val_ratio, seed):
    """Split ``entries`` per (cls_name, anomaly) so both ends keep both classes."""
    groups = {}
    for e in entries:
        groups.setdefault((e['cls_name'], int(e['anomaly'])), []).append(e)
    tr, va = [], []
    rng = random.Random(seed)
    for key in sorted(groups, key=lambda k: (str(k[0]), k[1])):
        g = sorted(groups[key], key=lambda e: e['img_path'])
        rng.shuffle(g)
        n_val = int(round(len(g) * val_ratio))
        va.extend(g[:n_val])
        tr.extend(g[n_val:])
    return tr, va


def build_source_manifest(root, out_path, seed=42, val_ratio=0.2):
    """Build source train/val manifest from a dataset ``meta.json``."""
    meta = json.load(open(os.path.join(root, 'meta.json')))
    normals_train = []
    for cls, entries in meta.get('train', {}).items():
        for e in entries:
            e = dict(e)
            normals_train.append(e)
    test_entries = []
    for cls, entries in meta.get('test', {}).items():
        for e in entries:
            test_entries.append(dict(e))
    tr, va = _stratified_split(test_entries, val_ratio, seed)
    manifest = {
        'root': os.path.abspath(root),
        'seed': seed,
        'val_ratio': val_ratio,
        'source': True,
        'train': normals_train + tr,
        'val': va,
    }
    _dump(manifest, out_path)
    return manifest


def build_target_manifest(root, out_path):
    """Build target eval manifest from a dataset ``meta.json`` test split."""
    meta = json.load(open(os.path.join(root, 'meta.json')))
    entries = []
    for cls, items in meta.get('test', {}).items():
        for e in items:
            entries.append(dict(e))
    manifest = {'root': os.path.abspath(root), 'eval': entries}
    _dump(manifest, out_path)
    return manifest


def materialize_split_dir(manifest, split, out_dir):
    """Create a dataset dir (class symlinks + meta.json) for ``Dataset``.

    ``meta['test']`` is set to ``manifest[split]`` so the legacy training entry
    (``Dataset(..., mode='test')``) trains on exactly that split.
    """
    os.makedirs(out_dir, exist_ok=True)
    root = manifest['root']
    grouped = {}
    for e in manifest[split]:
        grouped.setdefault(e['cls_name'], []).append(e)
    for cls in grouped:
        src = os.path.join(root, cls)
        dst = os.path.join(out_dir, cls)
        if os.path.isdir(src) and not os.path.exists(dst):
            os.symlink(src, dst)
    meta = {'train': {}, 'test': grouped}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    return out_dir


def _dump(manifest, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(manifest, f, indent=1)


def load_manifest(path):
    return json.load(open(path))


class ManifestDataset(data.Dataset):
    """Dataset over an explicit entry list (no cross-image state)."""

    def __init__(self, root, entries, transform, target_transform, cls_names=None, *, return_original=False):
        self.root = root
        self.entries = list(entries)
        self.transform = transform
        self.target_transform = target_transform
        self.return_original = return_original
        self.length = len(self.entries)
        if cls_names is None:
            cls_names = sorted({e['cls_name'] for e in self.entries})
        self.cls_names = cls_names
        self.obj_list = cls_names

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        d = self.entries[index]
        img_path, mask_path = d['img_path'], d.get('mask_path', '')
        anomaly = int(d['anomaly'])
        cls_name = d['cls_name']

        full = os.path.join(self.root, img_path)
        try:
            img = Image.open(full).convert('RGB')
        except Exception:
            cv = cv2.imread(full)
            if cv is None:
                raise ValueError(f'Cannot read image: {full}')
            img = Image.fromarray(cv2.cvtColor(cv, cv2.COLOR_BGR2RGB))

        if anomaly == 0:
            img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
        else:
            mask_full = os.path.join(self.root, mask_path)
            if os.path.isdir(mask_full) or not mask_path:
                img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
            else:
                try:
                    m = np.array(Image.open(mask_full).convert('L')) > 0
                except Exception:
                    cv = cv2.imread(mask_full, cv2.IMREAD_GRAYSCALE)
                    if cv is None:
                        raise ValueError(f'Cannot read mask: {mask_full}')
                    m = cv > 0
                img_mask = Image.fromarray(m.astype(np.uint8) * 255, mode='L')

        image = self.transform(img) if self.transform is not None else img
        if self.target_transform is not None:
            img_mask = self.target_transform(img_mask)
        item = {
            'img': image,
            'img_mask': img_mask,
            'cls_name': cls_name,
            'anomaly': anomaly,
            'img_path': full,
        }
        if self.return_original:
            item['original_img'] = img
        return item


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument('--source_root', default=None)
    ap.add_argument('--target_root', default=None)
    ap.add_argument('--out_dir', default='zero_shot/manifests')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--val_ratio', type=float, default=0.2)
    a = ap.parse_args()
    if a.source_root:
        m = build_source_manifest(a.source_root, os.path.join(a.out_dir, 'source.json'),
                                  seed=a.seed, val_ratio=a.val_ratio)
        print(f"source: train={len(m['train'])} val={len(m['val'])} -> {a.out_dir}/source.json")
    if a.target_root:
        name = os.path.basename(os.path.normpath(a.target_root))
        m = build_target_manifest(a.target_root, os.path.join(a.out_dir, f'target_{name}.json'))
        print(f"target {name}: eval={len(m['eval'])} -> {a.out_dir}/target_{name}.json")
