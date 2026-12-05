"""
Anomaly detection utilities for feature processing and map generation
"""
import torch
import torch.nn.functional as F
import numpy as np


def patch_token_margin(anomaly_features, normal_features, patch_tokens):
    """Return the anomaly-minus-normal cosine similarity for every native patch."""
    anomaly_sim = torch.cosine_similarity(
        patch_tokens, anomaly_features.unsqueeze(1), dim=2
    )  # [B, num_patches]

    normal_sim = torch.cosine_similarity(
        patch_tokens, normal_features.unsqueeze(1), dim=2
    )  # [B, num_patches]

    return anomaly_sim - normal_sim


def resize_patch_margin(anomaly_score, image_size):
    """Project [B, num_patches] anomaly scores to the image grid."""
    B = anomaly_score.shape[0]
    patch_size = int(np.sqrt(anomaly_score.shape[1]))
    anomaly_map = anomaly_score.reshape(B, patch_size, patch_size)
    
    # Resize to target image size
    anomaly_map = F.interpolate(
        anomaly_map.unsqueeze(1), 
        size=(image_size, image_size), 
        mode='bilinear', 
        align_corners=False
    ).squeeze(1)
    
    return anomaly_map


def generate_anomaly_map_from_tokens(anomaly_features, normal_features, patch_tokens, image_size):
    """Generate a pixel-level anomaly map from anomaly and normal token similarities."""
    margin = patch_token_margin(anomaly_features, normal_features, patch_tokens)
    return resize_patch_margin(margin, image_size)
