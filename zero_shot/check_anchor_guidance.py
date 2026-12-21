"""CUDA sanity checks before launching a V5 run."""
import random
import sys
from types import SimpleNamespace

import torch
from torch import nn

from zero_shot.anchor_guidance import AnchorGuidance, balanced_margin


def check(device):
    torch.manual_seed(17)
    scorer = SimpleNamespace(features_list=[6, 12, 18, 24], feature_dim=32, cross_attn=True)
    stems = nn.ModuleList([nn.Conv2d(16, 8, 1) for _ in range(2)]).to(device)
    head = SimpleNamespace(projections=stems)
    masks = torch.zeros(4, 1, 32, 32, device=device)
    masks[1, 0, 3, 3] = 1
    delta = torch.zeros(4, 1, 4, 4, device=device, requires_grad=True)
    loss = balanced_margin(delta, masks, 0.2)
    torch.testing.assert_close(loss, delta.new_tensor(0.2))
    grad, = torch.autograd.grad(loss, delta)
    if not (grad[1, 0, 0, 0] < 0 and grad[0, 0, 0, 0] > 0):
        raise RuntimeError('Small defect and background gradients must have opposite signs')
    tokens = [torch.randn(4, 32, device=device, requires_grad=True) for _ in range(8)]
    for mode in ('matched', 'prototype', 'shuffled'):
        module = AnchorGuidance(scorer, head, [12, 18], mode, 0.2).to(device)
        anchors = module.anchors((None, tokens[:4], tokens[4:]))
        torch.testing.assert_close(anchors[:, 0, 0], tokens[1])
        torch.testing.assert_close(anchors[:, 1, 1], tokens[6])
        stems.zero_grad(set_to_none=True)
        projected = [stem(torch.randn(4, 16, 4, 4, device=device)) for stem in stems]
        value = module(projected, anchors, masks, random.Random(17))
        value.backward()
        if any(t.grad is not None for t in tokens):
            raise RuntimeError('SCA anchors must stay frozen')
        for layer in [*stems, *module.readers]:
            g = layer.weight.grad
            if g is None or not torch.isfinite(g).all() or not g.abs().sum():
                raise RuntimeError(f'Invalid gradient for {mode}')
    print('V5 anchor checks passed', flush=True)


if __name__ == '__main__':
    check(sys.argv[1])
