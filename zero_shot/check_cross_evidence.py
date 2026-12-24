"""CUDA preflight for V7 local cross-attention."""
import sys

import torch
from torch.nn import functional as F

from zero_shot.cross_evidence import CrossEvidenceHead
from zero_shot.evidence import PatchRelationHead
from zero_shot.shared_evidence import SharedEvidenceHead, normalize_feature
from zero_shot.structural_map import StructuralMapHead


def check(device):
    torch.manual_seed(42)
    stems = PatchRelationHead(1024, 2).local_heads, StructuralMapHead([12, 18])
    baseline = SharedEvidenceHead(*stems).to(device)
    head = CrossEvidenceHead(*stems, 768).to(device)
    dino = [torch.randn(2, 1024, 32, 32, device=device) for _ in range(2)]
    clip = [torch.randn(2, 768, 37, 37, device=device) for _ in range(2)]
    with torch.no_grad():
        torch.testing.assert_close(head(dino + clip), baseline(dino))
        for block in head.cross:
            block.gamma.fill_(0.1)
        # Compare against direct patch slicing at a border and an interior position.
        block = head.cross[0]
        x = baseline.project(dino)[0]
        aligned = F.interpolate(clip[0], (32, 32), mode='bilinear', align_corners=False)
        q = block.query(normalize_feature(x)).view(2, 4, 8, 32, 32)
        k, v = block.kv(normalize_feature(aligned)).view(2, 2, 4, 8, 32, 32).unbind(1)
        result = block(x, clip[0])
        for i in (0, 16, 31):
            sl = slice(max(0, i-2), i+3)
            keys, values = [z[..., sl, sl].flatten(-2) for z in (k, v)]
            sim = (q[..., i, i, None] * keys).sum(2) / 8**0.5
            context = (sim.softmax(-1).unsqueeze(2) * values).sum(-1)
            ref = block.out(context.reshape(2, 32, 1, 1))[:, :, 0, 0]
            torch.testing.assert_close(result[:, :, i, i], x[:, :, i, i] + 0.1*ref, atol=2e-4, rtol=1e-3)
        single = head([a[:1] for a in dino + clip])
        for a, b in zip(head(dino + clip), single):
            torch.testing.assert_close(a[:1], b, atol=5e-4, rtol=1e-3)
    sum(y.square().mean() for y in head(dino + clip)).backward()
    for param in head.cross.parameters():
        if param.grad is None or not torch.isfinite(param.grad).all() or not param.grad.count_nonzero():
            raise RuntimeError('Invalid cross-attention gradient')
    print('V7 CUDA checks passed', flush=True)


if __name__ == '__main__':
    check(sys.argv[1])
