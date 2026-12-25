"""V8 preflight using synthetic frozen features and the real V2-F heads."""
import random
import sys

import torch
import torch.nn.functional as F

from zero_shot.counterfactual import effects, intervention_loss, relight, visible
from zero_shot.evidence import PatchRelationHead, pool_relation_regions
from zero_shot.intervention_audit import _compare, _measure
from zero_shot.shared_evidence import SharedEvidenceHead
from zero_shot.structural_map import StructuralMapHead
from zero_shot.train_joint_stage3 import JointStage3Model


class Fixture(JointStage3Model):
    def __init__(self, device):
        self.split_image = False
        self.config = {'patch_ratio': 0.01}
        self.arms = {}
        self.evidence = PatchRelationHead(1024, 2)
        self.head = SharedEvidenceHead(self.evidence.local_heads, StructuralMapHead([12, 18])).to(device)
        self.evidence.local_heads = torch.nn.ModuleList()
        self.evidence.to(device)
        self.calibration = {k: {'mean': 0., 'std': 1.} for k in ('z0', 'patch', 'pixel', 'relation')}
        self.structure_stats = {'pixel': self.calibration['pixel']}
        self.proj = torch.randn(1024, 3, 1, 1, device=device)

    def _dino_inputs(self, image):
        f = F.conv2d(F.avg_pool2d(image, 4), self.proj)
        # Include global context. With a strictly local stub, edits outside
        # the top 1% can cancel every local gradient in a paired difference.
        f = f + f.mean((-2, -1), keepdim=True)
        return [f], [f, f.tanh()], pool_relation_regions(f)

    def _z0(self, image, arms):
        yield 'frozen', image[0, 0].cpu(), float(image.mean())


def check(device):
    torch.manual_seed(42)
    scores = torch.tensor([0., 1., 2., 3.], device=device)
    assert effects(scores, 0.25)['effect_gap'] == 0
    assert effects(scores * 0, 0.25)['sensitivity'] == 0.25
    model = Fixture(device)
    x = torch.rand(3, 64, 64, device=device) - 0.5
    y = x.clone()
    y[:, 8:24, 8:24] += 0.3
    mask = (y != x).any(0, keepdim=True)
    pair = torch.stack((x, y))
    shifted = relight(pair, 0.9, 0.85, [0.5] * 3, [0.25] * 3)
    torch.testing.assert_close(shifted[0][:, ~mask[0]], shifted[1][:, ~mask[0]])
    assert visible(pair, shifted, mask, 64) and not visible(pair, pair * 0, mask, 64)

    def read(image):
        (_, features, tokens), (_, _, topk) = model.paired_inputs(image[None])
        return model.head(features)[0], model.evidence.relation_score(tokens), topk

    orig, edit = read(x), read(y)[:2]
    kwargs = dict(photometric_span=0.1, min_edit_pixels=64, aug_weight=0.1, image_margin=0.25)
    a, terms_a = intervention_loss(model, x, y, mask, orig, edit, dict(kwargs, cf_weight=0.), random.Random(8))
    b, terms_b = intervention_loss(model, x, y, mask, orig, edit, dict(kwargs, cf_weight=0.1), random.Random(8))
    torch.testing.assert_close(terms_a, terms_b)
    torch.testing.assert_close(b - a, 0.1 * (terms_b['effect_gap'] + terms_b['sensitivity']))
    b.backward()
    for name, weight in [('local', model.head.local_readouts[0].weight),
                         ('structure', model.head.structure_readout.weight),
                         ('relation', model.evidence.region_projection.weight)]:
        if weight.grad is None or not torch.isfinite(weight.grad).all() or not weight.grad.count_nonzero():
            raise RuntimeError(f'Invalid V8 training gradient for {name}')
    model.head.eval()
    model.evidence.eval()
    with torch.no_grad():
        normal, edited = _measure(model, x), _measure(model, y)
        metrics = _compare(normal, normal, mask, edited, edited)
        assert metrics['image_effect_gap'] == metrics['roi_effect_gap'] == 0
        assert 'roi_drift' not in _compare(normal, edited, None)
        score, heat = model.f_output(x[None], pixels=True)
        torch.testing.assert_close(score, normal[0]['image'])
        torch.testing.assert_close(torch.from_numpy(heat), normal[1])
    print('V8 paired views, losses, gradients and F inference checks passed', flush=True)


if __name__ == '__main__':
    check(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
