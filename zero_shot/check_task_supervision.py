"""CUDA checks for V6 task isolation and region supervision."""
import sys

import torch

from zero_shot.evidence import PatchRelationHead
from zero_shot.shared_evidence import SharedEvidenceHead
from zero_shot.structural_map import StructuralMapHead
from zero_shot.task_supervision import PrivateEvidenceHead, probe_gradients, region_losses, summarize_probes


def check(device):
    torch.manual_seed(17)
    relation = PatchRelationHead(1024, 2)
    structure = StructuralMapHead([12, 18])
    features = [torch.randn(4, 1024, 32, 32, device=device) for _ in range(2)]
    tokens = torch.randn(4, 16, 1024, device=device)
    masks = torch.zeros(4, 1, 518, 518, device=device)
    masks[1, 0, 7, 9] = 1
    masks[3, 0, 400:480, 400:480] = 1
    head = PrivateEvidenceHead(relation.local_heads, structure).to(device)
    baseline = SharedEvidenceHead(relation.local_heads, structure).to(device)
    relation.to(device)
    pixel, dense, image = head(features, with_image=True)
    torch.testing.assert_close((pixel, dense), head(features))
    torch.testing.assert_close(pixel, image)
    torch.testing.assert_close(pixel, baseline(features)[0], rtol=1e-4, atol=1e-4)
    with torch.no_grad():
        for readout in [*head.image_readouts, *head.local_readouts]:
            readout.weight[:, 64:].normal_(0., 0.05)
    pixel, dense, image = head(features, with_image=True)
    attn, local = region_losses(relation, tokens, image, masks)
    empty = region_losses(relation, tokens, image, torch.zeros_like(masks))
    if any(v.item() != 0 for v in empty):
        raise RuntimeError('Empty masks must not supervise attention')
    grad, = torch.autograd.grad(local, image, retain_graph=True)
    if grad[0::2].count_nonzero() or grad[1, :, :8, :8].sum() >= 0:
        raise RuntimeError('Incorrect normal or tiny-mask gradient')
    terms = dict(local_rank=image.square().mean(), local_mask=pixel.square().mean(),
                 structure_mask=dense.square().mean(), local_region=local)
    cfg = dict(local_rank_weight=0.5, edit_weight=1., attention_weight=0.05)
    row = probe_gradients(head, terms, cfg)
    if any(p.grad is not None for p in head.parameters()):
        raise RuntimeError('Diagnostics must not accumulate gradients')
    if any(s['valid'] != 1 for s in summarize_probes([row]).values()):
        raise RuntimeError('Missing shared gradients')
    (local + attn + terms['structure_mask'] + terms['local_mask']).backward()
    for g in (relation.query.grad, head.projections[0].weight.grad[64:96],
              head.projections[0].weight.grad[96:], head.image_readouts[0].weight.grad):
        if g is None or not torch.isfinite(g).all() or not g.count_nonzero():
            raise RuntimeError('Invalid or missing V6 gradients')
    print('V6 gradient, private-channel and region checks passed', flush=True)


if __name__ == '__main__':
    check(sys.argv[1])
