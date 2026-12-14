"""Gated fusion of the CLIP branch and a DINOv3 patch memory (inference only).

The offline comparison in ``DUAL_BRANCH_METHOD.md`` uses:

  * CLIP maps and DINO patch-memory maps are standardized with per-class
    statistics measured on held-out *normal* images;
  * the per-pixel agreement gate ``z_d + w * z_c * sigmoid((z_d - a) / tau)``
    opens the CLIP contribution only where the DINO memory also responds.

That gate needs no labels and no transductive statistic, so it can be plugged
into the regular test path.  Training is untouched: everything here is a
frozen, per-class, test-time construction.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from utils.dino_memory import (
    ClassPatchMemory,
    DINOv3PatchFeatures,
    combine_layer_maps,
    map_stats,
    resize_maps,
)


class GatedDualBranch:
    """Per-class DINO patch memory + normal calibration + agreement gating."""

    def __init__(
        self,
        layers=(6, 12, 18, 24),
        device="cuda:0",
        max_normal_per_class=80,
        calib_ratio=0.15,
        max_patches_per_layer=20000,
        knn_k=3,
        seed=42,
        gate_w=0.5,
        gate_a=1.0,
        gate_tau=0.5,
    ):
        self.layers = list(layers)
        self.device = device
        self.max_normal_per_class = int(max_normal_per_class)
        self.calib_ratio = float(calib_ratio)
        self.max_patches_per_layer = int(max_patches_per_layer)
        self.knn_k = int(knn_k)
        self.seed = int(seed)
        self.gate_w = float(gate_w)
        self.gate_a = float(gate_a)
        self.gate_tau = float(gate_tau)
        self.extractor = DINOv3PatchFeatures(layers=self.layers, device=device).eval()
        self.classes = {}

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @torch.no_grad()
    def build(self, mem_ds, groups, clip_map_fn, image_size, batch_size=4, logger=None):
        """Build memories for every class.

        Args:
            mem_ds: ``dataset.Dataset(mode="train")`` of normal images.
            groups: dict ``cls -> list of dataset indices``.
            clip_map_fn: callable ``image [1,3,H,W] -> [H,W] CPU tensor``
                computing the CLIP anomaly map (must not use DINO).
            image_size: side length of the CLIP maps.
        """
        for cls, indices in groups.items():
            indices = list(indices)
            if len(indices) > self.max_normal_per_class:
                g = torch.Generator().manual_seed(self.seed + (abs(hash(cls)) % 100000))
                perm = torch.randperm(len(indices), generator=g)[: self.max_normal_per_class]
                indices = [indices[i] for i in perm.tolist()]
            if len(indices) < 4:
                if logger is not None:
                    logger.warning("DualBranch: class %s has only %d normals; CLIP-only",
                                   cls, len(indices))
                continue

            n_calib = max(2, int(round(len(indices) * self.calib_ratio)))
            n_calib = min(n_calib, len(indices) - 2)
            mem_idx, calib_idx = indices[:-n_calib], indices[-n_calib:]

            mem_feats = [[] for _ in self.layers]
            for start in range(0, len(mem_idx), batch_size):
                batch = torch.stack(
                    [mem_ds[i]["img"] for i in mem_idx[start:start + batch_size]]
                ).to(self.device)
                feats = self.extractor(batch)
                for l, f in enumerate(feats):
                    mem_feats[l].append(f.cpu())
            mem_feats = [torch.cat(f, dim=0) for f in mem_feats]

            memory = ClassPatchMemory(
                max_patches_per_layer=self.max_patches_per_layer,
                knn_k=self.knn_k,
                seed=self.seed,
            ).build(mem_feats)
            memory.to(self.device)

            calib_feats = [[] for _ in self.layers]
            for start in range(0, len(calib_idx), batch_size):
                batch = torch.stack(
                    [mem_ds[i]["img"] for i in calib_idx[start:start + batch_size]]
                ).to(self.device)
                feats = self.extractor(batch)
                for l, f in enumerate(feats):
                    calib_feats[l].append(f)
            calib_feats = [torch.cat(f, dim=0).to(self.device) for f in calib_feats]

            dino_layers = memory.score(calib_feats)
            dino_stats = map_stats(dino_layers)
            dino_calib = resize_maps(
                combine_layer_maps(dino_layers, dino_stats), image_size
            )

            clip_calib = []
            for i in calib_idx:
                img = mem_ds[i]["img"].unsqueeze(0).to(self.device)
                clip_calib.append(clip_map_fn(img).cpu())
            clip_calib = torch.stack(clip_calib, dim=0)

            self.classes[cls] = {
                "memory": memory,
                "dino_stats": dino_stats,
                "dino_norm": (float(dino_calib.mean()), float(dino_calib.std().clamp_min(1e-6))),
                "clip_norm": (
                    float(clip_calib.mean()),
                    float(clip_calib.std().clamp_min(1e-6)),
                ),
                "n_memory": len(mem_idx),
                "n_calib": len(calib_idx),
            }
            if logger is not None:
                logger.info("DualBranch: %s memory=%d calib=%d", cls, len(mem_idx), len(calib_idx))
        return self

    def has_class(self, cls):
        return cls in self.classes

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def fuse(self, cls, clip_map, image, image_size):
        """Return the gated anomaly map for one image (CLIP map given)."""
        state = self.classes[cls]
        dino_layers = state["memory"].score(self.extractor(image))
        dino_map = combine_layer_maps(dino_layers, state["dino_stats"])[0]
        dino_map = resize_maps(dino_map.unsqueeze(0), image_size)[0].cpu()

        clip_z = (clip_map - state["clip_norm"][0]) / state["clip_norm"][1]
        dino_z = (dino_map - state["dino_norm"][0]) / state["dino_norm"][1]

        agree = torch.sigmoid((dino_z - self.gate_a) / self.gate_tau)
        fused = dino_z + self.gate_w * clip_z * agree
        return fused, {
            "clip_z": clip_z,
            "dino_z": dino_z,
            "agree": agree,
        }

    def release(self, cls):
        if cls in self.classes:
            self.classes[cls]["memory"].memory = []
