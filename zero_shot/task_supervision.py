"""V6 diagnostics and source-mask supervision for the F dual-calibration path."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from zero_shot.shared_evidence import SharedEvidenceHead


class PrivateEvidenceHead(SharedEvidenceHead):
    """Each projection has shared [0:64], pixel [64:96] and image [96:128] channels."""

    def __init__(self, local, structure):
        super().__init__(local, structure)
        if self.structure_start != 64 or self.projections[0].out_channels != 128:
            raise ValueError('Expected V2 64+64 stems')
        # Reuse the same initial local function. Both private readouts start at zero
        # on their last 32 inputs. No extra RNG consumption before G initialization.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            def narrow(old):
                layer = nn.Conv2d(96, old.out_channels, 1).to(old.weight)
                layer.weight.copy_(old.weight[:, :96])
                layer.bias.copy_(old.bias)
                return layer
            self.local_readouts = nn.ModuleList(narrow(layer) for layer in self.local_readouts)
            self.image_readouts = deepcopy(self.local_readouts)
            self.structure_readout = narrow(self.structure_readout)

    def forward(self, features, *, with_image=False):
        projected = self.project(features)
        pixels = [x[:, :96] for x in projected]
        shared = torch.stack(pixels).mean(0)
        structure = shared[:, 32:96] + self.structure_readout(shared)
        context = structure - structure.mean((-2, -1), keepdim=True)
        maps = self.local_logits(pixels), self.structure_predictor(torch.cat((structure, context), 1))
        if not with_image:
            return maps
        image = [layer(F.gelu(torch.cat((x[:, :64], x[:, 96:]), 1)))
                 for layer, x in zip(self.image_readouts, projected)]
        return (*maps, torch.stack(image).mean(0))


def region_losses(evidence, regions, image_local, masks):
    """Supervise the actual query's relative attention and local evidence on a 4x4 grid."""
    if evidence.relation_grids != (4,) or evidence.relations.norm_first:
        raise ValueError('V6 expects the post-norm V2 relation encoder with 16 regions')
    tokens = evidence.region_projection(F.layer_norm(regions, (regions.shape[-1],)))
    sequence = torch.cat((evidence.query.expand(len(tokens), -1, -1), tokens), 1) + evidence.positions
    # Same Q/K/V as TransformerEncoderLayer, averaging heads and excluding self mass.
    _, weights = evidence.relations.self_attn(sequence[:, :1], sequence, sequence, need_weights=True)
    attention = F.normalize(weights[:, 0, 1:].float(), p=1, dim=1)
    occupancy = F.adaptive_avg_pool2d(masks.float(), 4).flatten(1)
    target = F.normalize(occupancy, p=1, dim=1)
    count = (occupancy.sum(1) > 0).sum().clamp_min(1)
    # Log-mean-exp pooling within each region keeps tiny peaks without a hard argmax.
    h, w = image_local.shape[-2:]
    if h % 4 or w % 4:
        raise ValueError('Local grid must split evenly into 4x4 regions')
    blocks = image_local.float().unfold(2, h // 4, h // 4).unfold(3, w // 4, w // 4)
    logits = blocks.reshape(len(tokens), 16, -1).logsumexp(-1)
    return (-(target * attention.clamp_min(1e-8).log()).sum() / count,
            -(target * logits.log_softmax(1)).sum() / count)


def probe_gradients(head, terms, cfg):
    """Measure weighted loss gradients without modifying .grad or the optimizer."""
    image = cfg['local_rank_weight'] * terms['local_rank']
    pixel = 0.5 * (terms['local_mask'] + terms['structure_mask'])
    pixel = pixel + cfg['edit_weight'] * terms.get('structure_edit', 0.)
    if 'f_rank' in terms:
        image = image + terms['f_rank'] + cfg['anchor_weight'] * terms['f_anchor']
        pixel = pixel + cfg['region_weight'] * terms['small_region']
        pixel = pixel + cfg['background_weight'] * terms['background_consistency']
    if 'local_region' in terms:
        image = image + cfg['attention_weight'] * terms['local_region']
    # Relation-only losses and G have no path to the shared stems.
    params = [p.weight for p in head.projections]
    gi, gp = [torch.autograd.grad(loss, params, retain_graph=True) for loss in (image, pixel)]
    result = {}
    for layer, a, b in zip((12, 18), gi, gp):
        if isinstance(head, PrivateEvidenceHead):
            if torch.count_nonzero(a[64:96]) or torch.count_nonzero(b[96:]):
                raise RuntimeError('Cross-task gradient reached private channels')
            a, b = a[:64], b[:64]
        a, b = a.flatten().float(), b.flatten().float()
        n, m = a.norm(), b.norm()
        dot = torch.dot(a, b)
        values = torch.stack((n, m, dot / (n * m).clamp_min(1e-20)))
        if not torch.isfinite(values).all():
            raise RuntimeError('Non-finite gradient diagnostics')
        result[str(layer)] = values.tolist()
    return result


def summarize_probes(rows):
    summary = {}
    for layer in ('12', '18'):
        values = [row[layer] for row in rows]
        valid = [c for n, m, c in values if n > 0 and m > 0]
        summary[layer] = dict(samples=len(values), valid=len(valid),
                              mean_cosine=sum(valid) / len(valid) if valid else None,
                              conflict_rate=sum(c < 0 for c in valid) / len(valid) if valid else None,
                              image_norm=sum(x[0] for x in values) / len(values),
                              pixel_norm=sum(x[1] for x in values) / len(values))
    return summary
