"""Constraint-aware structural loss for the joint85 voxel head.

Every term is a differentiable relaxation of a brick_audit quantity under the
vote decoder (brick_audit.decode_votes with min_votes=1): each shape voxel
votes for one brick, and a brick is placed when at least one of its cells
votes for it. No reference brick layout is used, only the shape.

Notation. Shape S (occupied voxels). p_v(k): softmax vote of voxel v for class
k=(type, rx, ry), which names the brick b(v,k) of that type anchored at
(x-rx, y-ry, z). Votes are treated as independent draws.

Terms, each a per-sample mean over shape voxels (pairs for stability). The log
terms are divided by -log(eps), so an event of probability eps costs 1:

  overlap       -log P(no foreign brick lands on v), where a foreign brick is
                one that some other voxel votes for and v does not. Exact for
                independent votes:
                P = sum_k p_v(k) * prod_{u != v} [free_u(v) + p_u(b(v,k))],
                free_u(v) = P(the vote of u puts no brick on v).
                Zero exactly when v lies in the one brick it votes for.
  cover         -log P(v votes for a brick that lies inside S). When every vote
                is such a brick the decoded union equals S exactly.
  connectivity  geodesic distance of v to the ground layer in the voxel graph
                whose vertical edges are free (a stud connection) and whose
                horizontal edges cost -log P(both voxels vote for the same
                brick, one that lies inside S); the distance d enters as
                cap*(1-exp(-d/cap)). Zero when v has a stud path to the
                baseplate.
  stability     fraction of side-by-side voxel pairs that are a seam (different
                bricks) with no brick bridging the same pair directly above or
                below: the stacked-joint rule of brick laying. The baseplate
                bridges every seam of the ground layer. The solver's verdict is
                almost entirely grounding, so this term is an interlock
                preference; it is also what keeps bricks from dissolving.

With hard=True the same quantities are evaluated on the votes the decoder uses
(masked_votes: the best class among bricks inside S) and become counts: the
fraction of voxels with a foreign brick, without a stud path to the ground, and
the fraction of unbridged pairs.

Arrays are [B,Z,Y,X]; only the native 20-cube is used.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from brickbybrick.core import FOOTPRINTS
from brickbybrick.joint.encoding import TABLE

GRID = 20
PAD = max(max(f) for f in FOOTPRINTS) - 1
TERMS = ('overlap', 'cover', 'connectivity', 'stability')
OVERLAP_FORMS = ('nll', 'brick', 'expected')
BIG = 1e4    # distance of a voxel with no path to the ground


class VoteGeometry(nn.Module):
    """Fixed lookup tables for the 85 (type, rx, ry) classes."""

    def __init__(self):
        super().__init__()
        table = torch.from_numpy(TABLE.copy())
        sizes = torch.tensor(FOOTPRINTS)
        t, rx, ry = table[:, 0], table[:, 1], table[:, 2]
        sx, sy = sizes[t, 0], sizes[t, 1]
        self.classes = [(int(a), int(b), int(c)) for a, b, c in table.tolist()]
        self.starts = [0]
        for fx, fy in FOOTPRINTS:
            self.starts.append(self.starts[-1] + fx * fy)
        y, x = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing='ij')
        ax = x[None] - rx[:, None, None]
        ay = y[None] - ry[:, None, None]
        # Class k at (y,x) names a brick that fits the grid.
        self.register_buffer('ingrid', (ax >= 0) & (ay >= 0) & (ax + sx[:, None, None] <= GRID)
                             & (ay + sy[:, None, None] <= GRID), persistent=False)
        # A brick of type t anchored at (y,x) fits the grid.
        self.register_buffer('anchor_ok', (x[None] + sizes[:, 0, None, None] <= GRID)
                             & (y[None] + sizes[:, 1, None, None] <= GRID), persistent=False)
        self.register_buffer('inverse_area', 1. / (sx * sy).float(), persistent=False)
        # Class k at v and class k+1 at v+x name the same brick; k+sx for v+y.
        kx = torch.nonzero(rx + 1 < sx)[:, 0]
        ky = torch.nonzero(ry + 1 < sy)[:, 0]
        for name, value in (('kx', kx), ('kx_next', kx + 1), ('ky', ky), ('ky_next', ky + sx[ky])):
            self.register_buffer(name, value, persistent=False)
        # ----- tables of the exact overlap likelihood -----
        # Offsets between two cells of one brick: the neighbours whose vote can put a brick on a voxel.
        offsets = sorted({(ax - bx, ay - by) for fx, fy in FOOTPRINTS for ax in range(fx) for ay in range(fy)
                          for bx in range(fx) for by in range(fy)} - {(0, 0)})
        # reach[o,k]: the brick of class k also covers the cell at offset o from its voter.
        reach = torch.tensor([[float(0 <= rx + dx < FOOTPRINTS[t][0] and 0 <= ry + dy < FOOTPRINTS[t][1])
                               for t, rx, ry in self.classes] for dx, dy in offsets])
        self.register_buffer('reach_of_class', reach.t() > .5, persistent=False)
        self.register_buffer('reach_kernel', reach[:, :, None, None, None].clone(), persistent=False)
        self.register_buffer('miss_kernel', 1 - reach[:, :, None, None, None], persistent=False)
        self.offsets = offsets
        # One channel per (class k of the voxel v, other cell u of the brick b(v,k)): the class of u that
        # names the same brick and the offset v - u. pair_shift[k] lists the channels of class k with the
        # step from v to u; pair_blocks gives the channel range of every brick type.
        voter, offset, self.pair_shift, self.pair_blocks = [], [], [[] for _ in self.classes], []
        for t, (fx, fy) in enumerate(FOOTPRINTS):
            cells = [(cx, cy) for cy in range(fy) for cx in range(fx)]
            first = len(voter)
            for k, (vx, vy) in enumerate(cells):
                for ux, uy in cells:
                    if (ux, uy) != (vx, vy):
                        self.pair_shift[self.starts[t] + k].append((len(voter), ux - vx, uy - vy))
                        voter.append(self.starts[t] + uy * fx + ux)
                        offset.append(offsets.index((vx - ux, vy - uy)))
            if len(voter) > first:
                self.pair_blocks.append((t, first, len(voter)))
        self.register_buffer('pair_voter', torch.tensor(voter), persistent=False)
        self.register_buffer('pair_offset', torch.tensor(offset), persistent=False)

    # The three helpers below work on per-channel views (unbind) so that the backward pass of
    # each slice touches one channel, not the whole [B,85,Z,Y,X] tensor.
    def to_anchor(self, values, fill):
        """[B,85,Z,Y,X] at voxels -> list of 85 [B,Z,Y,X] at anchors: entry k at anchor a is values[k]
        at the cell of the brick anchored at a that class k describes; fill where that cell is outside."""
        channels = F.pad(values, (0, PAD, 0, PAD), value=fill).unbind(1)
        return [channels[k][:, :, ry:ry + GRID, rx:rx + GRID] for k, (_, rx, ry) in enumerate(self.classes)]

    def from_anchor(self, per_type, fill):
        """[B,14,Z,Y,X] at anchors -> [B,85,Z,Y,X] at voxels: out[k] at v is the value of brick
        b(v,k); fill where that brick has a negative anchor."""
        channels = F.pad(per_type, (PAD, 0, PAD, 0), value=fill).unbind(1)
        return torch.stack([channels[t][:, :, PAD - ry:PAD - ry + GRID, PAD - rx:PAD - rx + GRID]
                            for t, rx, ry in self.classes], 1)

    def per_brick(self, cells, reduce):
        """Combine the aligned cells of every brick: list of 85 [B,Z,Y,X] -> [B,14,Z,Y,X]."""
        out = []
        for t in range(len(FOOTPRINTS)):
            value = cells[self.starts[t]]
            for k in range(self.starts[t] + 1, self.starts[t + 1]):
                value = reduce(value, cells[k])
            out.append(value)
        return torch.stack(out, 1)


def _geodesic(shape, cost_x, cost_y, iterations):
    """Bellman-Ford distance to the ground layer inside the shape; BIG where there is no path."""
    ground = torch.zeros_like(shape)
    ground[:, 0] = shape[:, 0]
    d = torch.where(ground, 0., BIG).to(cost_x.dtype)
    for i in range(iterations):
        candidates = torch.stack([
            d,
            F.pad(d[:, 1:], (0, 0, 0, 0, 0, 1), value=BIG),            # from the voxel above
            F.pad(d[:, :-1], (0, 0, 0, 0, 1, 0), value=BIG),           # from the voxel below
            F.pad(d[..., 1:] + cost_x, (0, 1), value=BIG),             # from +x
            F.pad(d[..., :-1] + cost_x, (1, 0), value=BIG),            # from -x
            F.pad(d[..., 1:, :] + cost_y, (0, 0, 0, 1), value=BIG),    # from +y
            F.pad(d[..., :-1, :] + cost_y, (0, 0, 1, 0), value=BIG)])  # from -y
        new = torch.where(shape, candidates.amin(0), BIG)
        if i % 8 == 7 and torch.equal(new, d):
            break
        d = new
    return d


def _class_sums(values, kernel):
    """[B,85,Z,Y,X] -> [B,offsets,Z,Y,X]: sums of class channels selected by a 0/1 kernel. TF32 is
    switched off, its 10-bit mantissa is too coarse for probabilities that are later logged."""
    cudnn = torch.backends.cudnn
    with cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark, deterministic=cudnn.deterministic,
                     allow_tf32=False):
        return F.conv3d(values, kernel)


def feasible_classes(shape, geometry):
    """[B,85,Z,Y,X] bool: class k at the shape voxel v names a brick that lies inside the shape."""
    with torch.no_grad():
        mask = shape[:, None].expand(-1, len(geometry.classes), -1, -1, -1).float()
        inside = geometry.per_brick(geometry.to_anchor(mask, 0.), torch.mul) * geometry.anchor_ok[None, :, None]
        return geometry.from_anchor(inside, 0.) > .5


def masked_votes(logits, shape, geometry):
    """The votes the decoder uses, [B,Z,Y,X]: for every voxel the best class among bricks inside the shape.

    The one-stud brick always qualifies, so every shape voxel votes; the decoded bricks then cover the
    shape exactly and none of them leaves it. Voxels outside the shape get class 0 and do not vote.
    """
    shape = shape[:, :GRID, :GRID, :GRID].bool()
    return logits[:, :, :GRID, :GRID, :GRID].masked_fill(~feasible_classes(shape, geometry), -math.inf).argmax(1)


def _log_no_foreign(logits, logp, voting, mask, geometry):
    """log P(no brick that v did not vote for lands on v), exact for independent votes; [B,Z,Y,X].

    The vote of u != v harms v only if it names a brick that covers v and that brick is not the one v
    votes for:  P = sum_k p_v(k) * prod_{u != v} [free_u(v) + p_u(b(v,k))],  free_u(v) = P(the vote of
    u puts no brick on v). free is summed from the classes that miss v, never taken as one minus the
    rest, so the value and its gradient stay exact when u is sure of a brick over v.
    """
    top = logits.argmax(1, keepdim=True)
    others = logits.scatter(1, top, -math.inf)
    log_rest = torch.logsumexp(others, 1, keepdim=True) - torch.logsumexp(logits, 1, keepdim=True)   # log(1 - p_top)
    spread = torch.softmax(others, 1)                         # the vote given that it is not the top class
    # P(the vote misses the cell at each offset | not the top class): classes whose brick does not reach
    # that cell, and classes whose brick leaves the grid (the decoder rejects those votes).
    misses = (_class_sums(spread, geometry.miss_kernel)
              + _class_sums(spread.masked_fill(voting, 0.), geometry.reach_kernel))
    log_free = log_rest + torch.log(misses.clamp(1e-30, 1.))
    top_hits = geometry.reach_of_class[top[:, 0]].movedim(-1, 1) & voting.gather(1, top)
    log_free = torch.where(top_hits, log_free, torch.logaddexp(logp.gather(1, top), log_free))
    log_free = torch.where(mask, log_free, 0.)                # voxels outside the shape do not vote
    # Sum over all voters u = v - offset. Per-channel views keep each backward slice small.
    moved = F.pad(log_free, (PAD, PAD, PAD, PAD)).unbind(1)
    everyone = torch.stack([moved[o][:, :, PAD - dy:PAD - dy + GRID, PAD - dx:PAD - dx + GRID]
                            for o, (dx, dy) in enumerate(geometry.offsets)]).sum(0)
    # A voter u inside the brick b(v,k) is also harmless when it votes for that brick:
    # log(free + p) = log free + softplus(log p - log free).
    gain = F.softplus(logp[:, geometry.pair_voter] - log_free[:, geometry.pair_offset])
    gain = torch.where(voting[:, geometry.pair_voter], gain, 0.)
    own = [torch.zeros_like(everyone)] * len(geometry.classes)       # the one-stud brick has no other cell
    for t, first, last in geometry.pair_blocks:
        mx, my = FOOTPRINTS[t][0] - 1, FOOTPRINTS[t][1] - 1
        cells = F.pad(gain[:, first:last], (mx, mx, my, my)).unbind(1)
        for k in range(geometry.starts[t], geometry.starts[t + 1]):
            own[k] = torch.stack([cells[c - first][:, :, my + ey:my + ey + GRID, mx + ex:mx + ex + GRID]
                                  for c, ex, ey in geometry.pair_shift[k]]).sum(0)
    return (everyone + torch.logsumexp(logp + torch.stack(own, 1), 1)).clamp(max=0)


def structure_terms(logits, shape, geometry, hard=False, masked=True, overlap_form='nll', eps=1e-6,
                    connectivity_cap=4., connectivity_iterations=128):
    """Per-sample structural terms and diagnostics, each a [B] tensor.

    logits [B,85,Z,Y,X] (any grid >= 20), shape [B,Z,Y,X] bool. hard=True evaluates one vote per voxel:
    the decoder's (masked_votes) or, with masked=False, the plain argmax. overlap, cover and ungrounded
    are then fractions of voxels and stability a fraction of pairs.
    """
    logits = logits[:, :, :GRID, :GRID, :GRID].float()
    shape = shape[:, :GRID, :GRID, :GRID].bool()
    mask = shape[:, None]
    scale = -math.log(eps)
    count = shape.flatten(1).sum(1).clamp_min(1).float()

    def per_voxel(x):
        return (x * shape).flatten(1).sum(1) / count

    logp = F.log_softmax(logits, 1)
    # Only shape voxels vote, and only for bricks that fit the grid.
    voting = mask & geometry.ingrid[None, :, None]
    feasible = feasible_classes(shape, geometry)

    # ----- cover: the vote must be a brick inside the shape -----
    if hard:
        best = logits.argmax(1, keepdim=True)
        infeasible = per_voxel(1 - feasible.gather(1, best)[:, 0].float())      # before the decoder's mask
        if masked:
            best = logits.masked_fill(~feasible, -math.inf).argmax(1, keepdim=True)
        p = torch.zeros_like(logits).scatter_(1, best, 1.)
        cover = per_voxel(1 - (p * feasible).sum(1))
    else:
        p = logp.exp()
        infeasible = per_voxel(1 - (p * feasible).sum(1))
        # Rows outside the shape are masked later; keep them finite for the backward pass.
        cover = per_voxel(-torch.logsumexp(logp.masked_fill(mask & ~feasible, -math.inf), 1)) / scale
    valid = p * voting

    # ----- bricks placed by the votes: expected counts (and the two ablation forms of the overlap) -----
    with torch.set_grad_enabled(torch.is_grad_enabled() and not hard and overlap_form != 'nll'):
        if hard:
            log_not = torch.where(valid > .5, -math.inf, 0.)
        else:
            # log P(u does not vote k). The confident class is computed from the other logits, so the
            # value and its gradient stay exact when p -> 1.
            top = logits.argmax(1, keepdim=True)
            rest = (torch.logsumexp(logits.scatter(1, top, -math.inf), 1, keepdim=True)
                    - torch.logsumexp(logits, 1, keepdim=True))
            log_not = torch.where(voting, torch.log1p(-p.clamp(max=.5)).scatter(1, top, rest), 0.)
        log_none = geometry.per_brick(geometry.to_anchor(log_not, 0.), torch.add)    # log P(nobody votes b)
        none_back = geometry.from_anchor(log_none, 0.).exp()                         # the same for b(v,k)
        foreign = (1 - none_back - valid).clamp_min(0)        # P(b(v,k) is placed and v did not vote for it)
        claims = (1 - none_back).sum(1)                       # expected bricks on each grid cell
        extra = (claims * ~shape).flatten(1).sum(1) / count   # expected claims on empty cells
        bricks = (1 - log_none.exp()).flatten(1).sum(1)       # expected number of placed bricks
        if overlap_form == 'brick':                           # one factor per brick; stalls on contested voxels
            own_or_absent = (none_back + valid).clamp(max=1)
            overlap = per_voxel((math.log1p(eps) - torch.log(own_or_absent + eps)).sum(1).clamp_min(0)) / scale
        else:
            overlap = per_voxel(foreign.sum(1))

    # ----- overlap: no foreign brick on v -----
    if hard:
        overlapped = per_voxel((foreign.sum(1) > .5).float())
        overlap = overlapped
    else:
        log_ok = _log_no_foreign(logits, logp, voting, mask, geometry)
        overlapped = per_voxel(-torch.expm1(log_ok))
        if overlap_form == 'nll':
            overlap = per_voxel(-log_ok) / scale

    # ----- agreement of side-by-side voxels -----
    # Two voxels are joined when both vote for the same brick AND that brick lies inside the
    # shape; agreeing on a brick that sticks out earns no connection.
    pair_x = shape[..., :-1] & shape[..., 1:]
    pair_y = shape[..., :-1, :] & shape[..., 1:, :]
    if hard:
        votes = p * feasible
        same_x = (votes[:, geometry.kx, :, :, :-1] * votes[:, geometry.kx_next, :, :, 1:]).sum(1)
        same_y = (votes[:, geometry.ky, :, :-1, :] * votes[:, geometry.ky_next, :, 1:, :]).sum(1)
        cost_x = torch.where(pair_x & (same_x < .5), 1., 0.)          # a seam costs one unit
        cost_y = torch.where(pair_y & (same_y < .5), 1., 0.)
    else:
        votes = logp.masked_fill(~feasible, -math.inf)

        def agreement(first, second, pair):
            # A pair inside the shape always has a finite entry: the two-stud brick on exactly these voxels.
            return torch.logsumexp((first + second).masked_fill(~pair[:, None], 0.), 1).clamp(max=0)

        log_x = agreement(votes[:, geometry.kx, :, :, :-1], votes[:, geometry.kx_next, :, :, 1:], pair_x)
        log_y = agreement(votes[:, geometry.ky, :, :-1, :], votes[:, geometry.ky_next, :, 1:, :], pair_y)
        same_x, same_y = log_x.exp(), log_y.exp()
        cost_x = torch.where(pair_x, -log_x / scale, 0.)
        cost_y = torch.where(pair_y, -log_y / scale, 0.)

    # ----- connectivity: geodesic distance to the ground -----
    # Hard costs are integers and need no gradient, so that search simply runs until it has converged.
    distance = _geodesic(shape, cost_x, cost_y, 4096 if hard else connectivity_iterations)
    connectivity = per_voxel(-connectivity_cap * torch.expm1(-distance / connectivity_cap))
    if hard:
        ungrounded = per_voxel((distance >= .5).float())
    else:
        ungrounded = per_voxel(-torch.expm1(-distance * scale))      # P(the most likely path is broken)

    # ----- stability: seams that no brick bridges directly above or below -----
    def unbridged(same, pair):
        seam = torch.where(pair, 1 - same.clamp(max=1), 1.)   # 1 where the pair does not exist
        above = F.pad(seam[:, 1:], (0, 0, 0, 0, 0, 1), value=1.)
        below = F.pad(seam[:, :-1], (0, 0, 0, 0, 1, 0), value=0.)    # the baseplate bridges the ground layer
        return (seam * above * below * pair).flatten(1).sum(1), (seam * pair).flatten(1).sum(1)

    ux, sx = unbridged(same_x, pair_x)
    uy, sy = unbridged(same_y, pair_y)
    pairs = (pair_x.flatten(1).sum(1) + pair_y.flatten(1).sum(1)).clamp_min(1).float()
    return dict(
        overlap=overlap, cover=cover, connectivity=connectivity, stability=(ux + uy) / pairs,
        # diagnostics
        overlapped=overlapped, foreign=per_voxel(foreign.sum(1)), infeasible=infeasible, extra=extra,
        ungrounded=ungrounded, seams=(sx + sy) / pairs, bricks=bricks, singles=per_voxel(valid[:, 0]),
        voxels=count)


def refine_votes(logits, shape, geometry=None, steps=200, lr=.1, overlap_weight=1., cover_weight=5.,
                 connectivity_weight=1., stability_weight=.5, **settings):
    """Test-time refinement of a prediction: gradient steps on the vote logits themselves.

    The structural terms need no labels, so they can be lowered for one given shape after the network
    has run. logits [B,85,Z,Y,X], shape [B,Z,Y,X] bool; returns refined logits on the native 20-cube.
    The stability weight falls linearly to zero so that the last steps only serve the constraints.
    """
    geometry = geometry or VoteGeometry().to(logits.device)
    shape = shape[:, :GRID, :GRID, :GRID].bool()
    with torch.enable_grad():
        votes = logits[:, :, :GRID, :GRID, :GRID].detach().float().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([votes], lr=lr)
        for step in range(steps):
            terms = structure_terms(votes, shape, geometry, **settings)
            loss = (overlap_weight * terms['overlap'] + cover_weight * terms['cover']
                    + connectivity_weight * terms['connectivity']
                    + stability_weight * (1 - step / max(steps - 1, 1)) * terms['stability']).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return votes.detach()


class StructuralJointLoss(nn.Module):
    """Occupancy BCE + optional reference cross-entropy + the four structural terms."""

    def __init__(self, occupancy_weight=1., joint_weight=0., overlap_weight=1., cover_weight=5.,
                 connectivity_weight=1., stability_weight=.5, overlap_form='nll', occupancy_pos_weight=1.,
                 eps=1e-6, connectivity_cap=4., connectivity_iterations=128):
        super().__init__()
        self.weights = dict(occupancy=occupancy_weight, joint=joint_weight, overlap=overlap_weight,
                            cover=cover_weight, connectivity=connectivity_weight, stability=stability_weight)
        if any(not math.isfinite(w) or w < 0 for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError('Finite nonnegative weights required, at least one positive')
        if overlap_form not in OVERLAP_FORMS:
            raise ValueError(f'overlap_form must be one of {OVERLAP_FORMS}')
        if not math.isfinite(occupancy_pos_weight) or occupancy_pos_weight <= 0:
            raise ValueError('Bad BCE positive weight')
        if (not 1e-12 <= eps < 1e-2 or not math.isfinite(connectivity_cap) or connectivity_cap < 1
                or connectivity_iterations < 1):
            raise ValueError('Bad structural settings')
        self.settings = dict(overlap_form=overlap_form, eps=eps, connectivity_cap=connectivity_cap,
                             connectivity_iterations=connectivity_iterations)
        self.geometry = VoteGeometry()
        self.register_buffer('pos_weight', torch.tensor(float(occupancy_pos_weight)))

    def structure(self, logits, shape, hard=False):
        return structure_terms(logits, shape, self.geometry, hard=hard, **self.settings)

    def forward(self, pred, batch, scale=None):
        """scale: optional {term: multiplier} applied to the weights in the total (a training schedule)."""
        crop = (slice(None), slice(None), slice(0, GRID), slice(0, GRID), slice(0, GRID))
        target = batch['occupancy'].float()[crop]
        occupancy = F.binary_cross_entropy_with_logits(pred['occupancy'].float()[crop], target,
                                                       pos_weight=self.pos_weight)
        logits = pred['joint_logits'].float()
        # The clean shape is the only supervision the structural terms use. With all four weights at
        # zero (a cross-entropy control run) they are still reported, without a backward pass.
        with torch.set_grad_enabled(torch.is_grad_enabled() and any(self.weights[k] > 0 for k in TERMS)):
            terms = self.structure(logits, target[:, 0] > .5)
        mask = batch['valid_mask'].float()
        count = mask.flatten(1).sum(1).clamp_min(1)
        joint = F.cross_entropy(logits, batch['joint_class'], ignore_index=-100, reduction='none')
        parts = dict(occupancy=occupancy, joint=((joint * mask).flatten(1).sum(1) / count).mean(),
                     **{k: terms[k].mean() for k in TERMS})
        scale = scale or {}
        parts['total'] = sum(self.weights[k] * scale.get(k, 1.) * parts[k] for k in self.weights)
        with torch.no_grad():
            for key in ('overlapped', 'infeasible', 'ungrounded'):
                parts[f'soft_{key}'] = terms[key].mean()
        return parts

    @torch.no_grad()
    def hard_metrics(self, pred, batch):
        """Sums over the batch of the structure counts of the decoder's votes (see structure_terms)."""
        shape = batch['occupancy'][:, 0, :GRID, :GRID, :GRID] > .5
        terms = self.structure(pred['joint_logits'], shape, hard=True)
        voxels = terms['voxels']
        clean = (terms['overlapped'] == 0) & (terms['cover'] == 0)
        grounded = terms['ungrounded'] == 0
        return dict(samples=float(len(voxels)), voxels=float(voxels.sum()),
                    overlapped_voxels=float((terms['overlapped'] * voxels).sum()),
                    foreign_claims=float((terms['foreign'] * voxels).sum()),
                    infeasible_votes=float((terms['infeasible'] * voxels).sum()),
                    ungrounded_voxels=float((terms['ungrounded'] * voxels).sum()),
                    single_stud_votes=float((terms['singles'] * voxels).sum()),
                    bricks=float(terms['bricks'].sum()),
                    unbridged=float(terms['stability'].sum()), seams=float(terms['seams'].sum()),
                    overlap_free=float(clean.sum()), grounded=float(grounded.sum()),
                    valid_structures=float((clean & grounded).sum()))


def summarise_hard(sums):
    """Turn accumulated hard_metrics sums into rates. They describe the votes before any repair:
    'grounded' here asks every voxel for a stud path through bricks all of whose cells agree."""
    n = max(sums['samples'], 1.)
    v = max(sums['voxels'], 1.)
    return dict(hard_overlapped_voxel_fraction=sums['overlapped_voxels'] / v,
                hard_foreign_claims_per_voxel=sums['foreign_claims'] / v,
                hard_infeasible_votes_per_voxel=sums['infeasible_votes'] / v,
                hard_ungrounded_voxel_fraction=sums['ungrounded_voxels'] / v,
                hard_single_stud_vote_share=sums['single_stud_votes'] / v,
                hard_bricks_per_structure=sums['bricks'] / n,
                hard_unbridged_pair_fraction=sums['unbridged'] / n,
                hard_seam_pair_fraction=sums['seams'] / n,
                hard_overlap_free_structures=sums['overlap_free'] / n,
                hard_grounded_structures=sums['grounded'] / n,
                hard_valid_structures=sums['valid_structures'] / n)
