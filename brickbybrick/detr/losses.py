"""Hungarian set supervision plus differentiable soft-box geometry losses."""
import torch
from torch import nn
import torch.nn.functional as F
from brickbybrick.core import FOOTPRINTS
from brickbybrick.detr.geometry import NO_OBJECT, match_cost


def type_sizes(device):
    return torch.tensor([(sx, sy, 1) for sx, sy in FOOTPRINTS], device=device, dtype=torch.float32)


def conditioned_anchor_logits(logits, sizes):
    """Suppress coordinates where a selected type would leave the native grid."""
    valid = torch.arange(20, device=logits.device) <= (20 - sizes[..., :, None])
    return logits.float().masked_fill(~valid, -1e4)


def expected_boxes(pred):
    """Soft box surrogate; expectation over type-conditioned coordinate distributions.

    Not an exact marginal voxel occupancy. Hard inference uses categorical MAP.
    """
    logits = pred['anchor_logits'].float()
    sizes = type_sizes(logits.device)
    # [...,14,3,20]; tiny compared with voxel masks.
    conditioned = conditioned_anchor_logits(logits.unsqueeze(-3), sizes)
    anchors_by_type = (conditioned.softmax(-1) * torch.arange(20, device=logits.device)).sum(-1)
    type_prob = pred['type_logits'][..., :14].float().softmax(-1)
    anchor = (anchors_by_type * type_prob[..., :, None]).sum(-2)
    size = type_prob @ sizes
    return anchor, size


def box_masks(anchor, sizes, temperature=.2):
    centers = torch.arange(20, device=anchor.device, dtype=torch.float32) + .5
    distance_start = centers - anchor[..., :, None]
    distance_end = anchor[..., :, None] + sizes[..., :, None] - centers
    membership = (distance_start / temperature).sigmoid() * (distance_end / temperature).sigmoid()
    mx, my, mz = membership.unbind(-2)
    return mz[..., :, None, None] * my[..., None, :, None] * mx[..., None, None, :]


def hard_masks(bricks):
    centers = torch.arange(20, device=bricks.device)
    dims = torch.cat([bricks[:, :2], torch.ones_like(bricks[:, :1])], -1)
    a = bricks[:, 2:]
    inside = (centers >= a[..., :, None]) & (centers < (a + dims)[..., :, None])
    mx, my, mz = inside.unbind(-2)
    return (mz[..., :, None, None] & my[..., None, :, None] & mx[..., None, None, :]).float()


class BrickSetLoss(nn.Module):
    def __init__(self, type_weight=1., anchor_weight=2., geometry_weight=1., overlap_weight=0.,
                 coverage_weight=0., no_object_weight=.1, auxiliary_weight=.5,
                 match_type_cost=1., match_anchor_cost=2., temperature=.2, mask_chunk=32):
        super().__init__()
        weights = dict(type=type_weight, anchor=anchor_weight, geometry=geometry_weight,
                       overlap=overlap_weight, coverage=coverage_weight)
        if any(v < 0 for v in weights.values()) or not sum(weights.values()) > 0:
            raise ValueError('Loss weights must be nonnegative, with at least one positive')
        if no_object_weight <= 0 or auxiliary_weight < 0 or temperature <= 0 or mask_chunk < 1:
            raise ValueError('Invalid loss configuration')
        if min(match_type_cost, match_anchor_cost) < 0 or match_type_cost + match_anchor_cost == 0:
            raise ValueError('Invalid matching costs')
        self.weights = weights
        self.auxiliary_weight = auxiliary_weight
        self.match_type_cost, self.match_anchor_cost = match_type_cost, match_anchor_cost
        self.temperature, self.mask_chunk = temperature, mask_chunk
        class_weights = torch.ones(15)
        class_weights[NO_OBJECT] = no_object_weight
        self.register_buffer('class_weights', class_weights)

    @torch.no_grad()
    def match(self, pred, targets):
        results = []
        sizes = type_sizes(pred['type_logits'].device)
        for batch, target in enumerate(targets):
            t, xyz = target['types'], target['anchors']
            q = pred['type_logits'].shape[1]
            if len(t) == 0:
                empty = torch.empty(0, dtype=torch.long, device=t.device)
                results.append((empty, empty))
                continue
            # Q,N,3,20. Coordinate likelihoods are conditional on target type.
            logits = conditioned_anchor_logits(pred['anchor_logits'][batch, :, None], sizes[t][None])
            idx = xyz[None, :, :, None].expand(q, -1, -1, 1)
            coordinate_cost = -logits.log_softmax(-1).gather(-1, idx).squeeze(-1).mean(-1)
            class_cost = -pred['type_logits'][batch].float().log_softmax(-1)[:, t]
            cost = self.match_type_cost * class_cost + self.match_anchor_cost * coordinate_cost
            qi, ti = match_cost(cost.cpu().numpy())
            results.append((torch.as_tensor(qi, device=t.device), torch.as_tensor(ti, device=t.device)))
        return results

    def supervised(self, pred, targets, include_geometry=True):
        matches = self.match(pred, targets)
        logits = pred['type_logits'].float()
        labels = torch.full(logits.shape[:2], NO_OBJECT, dtype=torch.long, device=logits.device)
        anchor_pred, target_xyz, target_types, target_bricks, query_boxes = [], [], [], [], []
        anchors, sizes = expected_boxes(pred) if include_geometry and self.weights['geometry'] else (None, None)
        for i, (qi, ti) in enumerate(matches):
            if not len(qi):
                continue
            labels[i, qi] = targets[i]['types'][ti]
            anchor_pred.append(pred['anchor_logits'][i, qi].float())
            target_xyz.append(targets[i]['anchors'][ti])
            target_types.append(targets[i]['types'][ti])
            target_bricks.append(targets[i]['bricks'][ti])
            if anchors is not None:
                query_boxes.append((anchors[i, qi], sizes[i, qi]))
        type_loss = F.cross_entropy(logits.transpose(1, 2), labels, weight=self.class_weights)
        zero = logits.sum() * 0 + pred['anchor_logits'].float().sum() * 0
        anchor_loss, geometry_loss = zero, zero
        if anchor_pred:
            types = torch.cat(target_types)
            conditioned = conditioned_anchor_logits(torch.cat(anchor_pred), type_sizes(logits.device)[types])
            anchor_loss = F.cross_entropy(conditioned.reshape(-1, 20), torch.cat(target_xyz).reshape(-1))
            if anchors is not None:
                matched_a = torch.cat([v[0] for v in query_boxes])
                matched_s = torch.cat([v[1] for v in query_boxes])
                bricks = torch.cat(target_bricks)
                total = zero
                for start in range(0, len(bricks), self.mask_chunk):
                    end = start + self.mask_chunk
                    pm = box_masks(matched_a[start:end], matched_s[start:end], self.temperature).flatten(1)
                    gm = hard_masks(bricks[start:end]).flatten(1)
                    total = total + (1 - (2 * (pm * gm).sum(-1) + 1) / (pm.sum(-1) + gm.sum(-1) + 1)).sum()
                geometry_loss = total / len(bricks)
        return dict(type=type_loss, anchor=anchor_loss, geometry=geometry_loss)

    def forward(self, pred, batch):
        losses = self.supervised(pred, batch['targets'])
        zero = pred['type_logits'].float().sum() * 0
        losses['overlap'], losses['coverage'] = zero, zero
        if self.weights['overlap'] or self.weights['coverage']:
            a, s = expected_boxes(pred)
            presence = 1 - pred['type_logits'].float().softmax(-1)[..., NO_OBJECT]
            total, squared = 0, 0
            for start in range(0, a.shape[1], self.mask_chunk):
                end = start + self.mask_chunk
                m = box_masks(a[:, start:end], s[:, start:end], self.temperature)
                m = m * presence[:, start:end, None, None, None]
                total = total + m.sum(1)
                squared = squared + m.square().sum(1)
            target = batch['occupancy'].float()
            # Pairwise query intersections, computed without a QxQxvolume tensor.
            losses['overlap'] = ((total.square() - squared).clamp_min(0).sum((1,2,3)) /
                                 (2 * target.sum((1,2,3)).clamp_min(1))).mean()
            diff = (total - target).square()
            fg = (diff * target).sum((1,2,3)) / target.sum((1,2,3)).clamp_min(1)
            bg = (diff * (1 - target)).sum((1,2,3)) / (1 - target).sum((1,2,3)).clamp_min(1)
            losses['coverage'] = (fg + bg).mean()
        losses['auxiliary'] = zero
        aux = pred.get('aux_outputs', [])
        if self.auxiliary_weight and aux:
            for output in aux:
                layer = self.supervised(output, batch['targets'], include_geometry=False)
                losses['auxiliary'] = losses['auxiliary'] + sum(self.weights[k] * layer[k] for k in ('type','anchor')) / len(aux)
        losses['total'] = sum(self.weights[k] * losses[k] for k in self.weights) + self.auxiliary_weight * losses['auxiliary']
        return losses
