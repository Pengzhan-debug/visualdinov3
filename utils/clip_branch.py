"""Load the existing VisualAD checkpoint and produce CLIP anomaly maps.

This module mirrors the loading / inference logic in ``test.py`` so that the
dual-branch verification script does not depend on the full test pipeline
(which also runs DINO graph refinement and MuSc scoring).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.anomaly_detection import generate_anomaly_map_from_tokens


def load_clip_branch(checkpoint_path, device):
    """Load model tokens, SAF transforms, optional SCA and spatial refiner."""
    import VisualAD_lib

    device = torch.device(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    backbone = checkpoint.get("backbone", "ViT-L/14@336px")
    image_size = checkpoint.get("image_size", 518)
    features_list = checkpoint.get("features_list", [6, 12, 18, 24])

    model, _ = VisualAD_lib.load(backbone, device=device)
    model.eval()
    model.to(device)

    feature_dim = model.visual.embed_dim
    model.visual.anomaly_token.data = checkpoint["anomaly_token"].to(device)
    model.visual.normal_token.data = checkpoint["normal_token"].to(device)

    # ---- feature transforms (same compatibility logic as test.py) ----
    layer_transforms = nn.ModuleDict()
    if "layer_transforms" in checkpoint:
        ltransforms = checkpoint["layer_transforms"]
        if "_shared_adapter" in ltransforms:
            from utils.feature_transform import SharedBottleneckAdapter
            from utils.training_utils import _LayerAdapterWrapper

            bn_dim = checkpoint.get("bottleneck_dim", 64)
            adapter = SharedBottleneckAdapter(
                embed_dim=feature_dim,
                bottleneck=bn_dim,
                num_layers=len(features_list),
                init_scale=0.01,
            ).to(device)
            adapter.load_state_dict(ltransforms["_shared_adapter"])
            adapter.eval()
            for i, layer_id in enumerate(features_list):
                layer_transforms[f"layer_{layer_id}"] = _LayerAdapterWrapper(adapter, i)
        else:
            first_key = list(ltransforms.keys())[0]
            has_norm = any("norm" in k for k in ltransforms[first_key].keys())
            if has_norm:
                from utils.feature_transform import ResidualMLPTransform as MLPClass
            else:
                from utils.feature_transform import FeatureTransformMLP as MLPClass

            for layer_name, state_dict in ltransforms.items():
                hidden_dim = state_dict["mlp.0.weight"].shape[0]
                mlp = MLPClass(
                    input_dim=feature_dim,
                    hidden_dim=hidden_dim,
                    output_dim=feature_dim,
                    dropout=0.0,
                ).to(device)
                mlp.load_state_dict(state_dict)
                mlp.eval()
                layer_transforms[layer_name] = mlp

    # ---- optional SCA ----
    cross_attn = None
    if "cross_attn" in checkpoint:
        from utils.spatial_cross_attention import build_layer_adaptive_cross_attention

        cfg = checkpoint.get("cross_attn_config", {})
        cross_attn = build_layer_adaptive_cross_attention(
            layers=features_list,
            embed_dim=feature_dim,
            num_anchors=cfg.get("num_anchors", 4),
            dropout=cfg.get("dropout", 0.1),
            res_scale_init=cfg.get("res_scale_init", 0.01),
        ).to(device)
        cross_attn.load_state_dict(checkpoint["cross_attn"])
        cross_attn.eval()

    # ---- legacy per-layer token offsets ----
    layer_anomaly_offsets = {}
    layer_normal_offsets = {}
    if "layer_anomaly_offsets" in checkpoint:
        for k, v in checkpoint["layer_anomaly_offsets"].items():
            layer_anomaly_offsets[k] = v.to(device)
    if "layer_normal_offsets" in checkpoint:
        for k, v in checkpoint["layer_normal_offsets"].items():
            layer_normal_offsets[k] = v.to(device)

    # ---- optional spatial refiner ----
    spatial_refiner = None
    if "spatial_refiner" in checkpoint:
        from utils.spatial_refinement import SpatialRefinement

        spatial_refiner = SpatialRefinement().to(device)
        spatial_refiner.load_state_dict(checkpoint["spatial_refiner"])
        spatial_refiner.eval()

    return {
        "model": model,
        "layer_transforms": layer_transforms,
        "cross_attn": cross_attn,
        "spatial_refiner": spatial_refiner,
        "layer_anomaly_offsets": layer_anomaly_offsets,
        "layer_normal_offsets": layer_normal_offsets,
        "image_size": image_size,
        "features_list": features_list,
        "feature_dim": feature_dim,
        "backbone": backbone,
        "checkpoint_path": checkpoint_path,
    }


@torch.no_grad()
def compute_clip_maps(branch, image):
    """Return per-layer CLIP anomaly maps ``[B, S, S]`` and CLS features.

    This is the CLIP-only path: no DINO graph refinement is applied.
    """
    model = branch["model"]
    features_list = branch["features_list"]
    image_size = branch["image_size"]
    layer_transforms = branch["layer_transforms"]
    feature_dim = branch["feature_dim"]
    device = image.device

    out = model.encode_image(image, features_list)
    anomaly_features = out["anomaly_features"]
    normal_features = out["normal_features"]
    patch_tokens = out["patch_tokens"]
    patch_start_idx = out["patch_start_idx"]

    patch_features_list = [pt[:, patch_start_idx:, :] for pt in patch_tokens]

    if branch["cross_attn"] is not None:
        adapted = branch["cross_attn"](
            anomaly_features, normal_features, patch_features_list, features_list
        )
        anomaly_features_list = [a["anomaly"] for a in adapted]
        normal_features_list = [a["normal"] for a in adapted]
    else:
        anomaly_features_list = []
        normal_features_list = []
        for layer_id in features_list:
            anom_off = branch["layer_anomaly_offsets"].get(
                f"layer_{layer_id}", torch.zeros(feature_dim, device=device)
            )
            norm_off = branch["layer_normal_offsets"].get(
                f"layer_{layer_id}", torch.zeros(feature_dim, device=device)
            )
            anomaly_features_list.append(anomaly_features + anom_off)
            normal_features_list.append(normal_features + norm_off)

    maps = []
    for idx, patch_feature in enumerate(patch_tokens):
        anomaly_feat_norm = F.normalize(anomaly_features_list[idx], dim=1, eps=1e-8)
        normal_feat_norm = F.normalize(normal_features_list[idx], dim=1, eps=1e-8)

        transform_key = f"layer_{features_list[idx]}"
        if transform_key in layer_transforms:
            b, n, d = patch_feature.shape
            patch_feature = layer_transforms[transform_key](
                patch_feature.view(-1, d)
            ).view(b, n, d)

        anomaly_map = generate_anomaly_map_from_tokens(
            anomaly_feat_norm,
            normal_feat_norm,
            patch_feature[:, patch_start_idx:, :],
            image_size,
        )
        if branch["spatial_refiner"] is not None:
            anomaly_map = branch["spatial_refiner"](anomaly_map)
        maps.append(anomaly_map)

    return maps, out.get("class_features")


def consistency_fusion(anomaly_maps_list, eps=1e-8):
    """Copy of the layer-consistency fusion used in ``test.py``."""
    n_layers = len(anomaly_maps_list)
    if n_layers == 1:
        return anomaly_maps_list[0]

    M = torch.stack(anomaly_maps_list, dim=0)  # [L, H, W]
    local_mean = F.avg_pool2d(M.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    local_var = F.avg_pool2d(
        (M.unsqueeze(1) - local_mean.unsqueeze(1)) ** 2,
        kernel_size=5,
        stride=1,
        padding=2,
    ).squeeze(1)
    consistency = 1.0 / (1.0 + local_var)
    layer_cons = consistency.view(n_layers, -1).mean(dim=-1)
    weights = F.softmax(layer_cons / 0.5, dim=0)
    return (weights.view(n_layers, 1, 1) * M).sum(dim=0)
