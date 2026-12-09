"""Structural loss: brute-force reference, audit equivalence, zero set, gradients."""
import heapq
import importlib.util
import itertools
import math
import unittest
import numpy as np
from brickbybrick.core import FOOTPRINTS, encode
from brickbybrick.joint.encoding import START, TABLE, encode_joint
from brickbybrick.common.brick_audit import audit_bricks, decode_votes
from brickbybrick.common.greedy_bricks import pack_bricks

HAS_TORCH = importlib.util.find_spec('torch') is not None
EPS = 1e-6
SCALE = -math.log(EPS)


def labels_of(bricks):
    d = encode(bricks)
    return encode_joint(d['brick_type'], d['anchor_offset'], d['valid_mask']), d['valid_mask']


def brute_force(p_all, ingrid, shape, cap=4.):
    """Loop-over-bricks reference. p_all [85,Z,Y,X] float64 softmax, ingrid [85,Y,X] bool, shape [Z,Y,X] bool."""
    G = 20
    n = int(shape.sum())
    p = p_all * ingrid[:, None]            # the decoder rejects votes for bricks that leave the grid
    cells_of = {}
    for t, (sx, sy) in enumerate(FOOTPRINTS):
        for z in range(G):
            if not shape[z].any():
                continue
            for ay in range(G - sy + 1):
                for ax in range(G - sx + 1):
                    cells = [(z, ay + j, ax + i, int(START[t]) + j * sx + i) for j in range(sy) for i in range(sx)]
                    if any(shape[c[:3]] for c in cells):
                        cells_of[(t, ax, ay, z)] = cells
    foreign = np.zeros(shape.shape)
    brick_nll = np.zeros(shape.shape)
    claims = np.zeros(shape.shape)
    same = {}
    bricks = 0.
    for cells in cells_of.values():
        votes = [p[k, z, y, x] if shape[z, y, x] else 0. for z, y, x, k in cells]
        none = float(np.prod([1 - v for v in votes]))
        bricks += 1 - none
        for i, ((z, y, x, k), v) in enumerate(zip(cells, votes)):
            claims[z, y, x] += 1 - none
            if shape[z, y, x]:
                foreign[z, y, x] += (1 - none) - v
                brick_nll[z, y, x] += -(math.log(min(none + v, 1.) + EPS) - math.log1p(EPS))
        if not all(shape[c[:3]] for c in cells):
            continue                      # only bricks inside the shape join their cells
        for a, (za, ya, xa, _) in enumerate(cells):
            for b, (zb, yb, xb, _) in enumerate(cells):
                if (yb - ya, xb - xa) in ((0, 1), (1, 0)):
                    key = ((za, ya, xa), (zb, yb, xb))
                    same[key] = same.get(key, 0.) + votes[a] * votes[b]
    voxels = list(zip(*np.nonzero(shape)))
    # P(no foreign brick on v) = sum_k p_v(k) * prod_{u != v} [P(the vote of u misses v) + p_u(b(v,k))]
    clean = {}
    for z, y, x in voxels:
        free, voters = {}, [u for u in voxels if u[0] == z and u != (z, y, x)]
        for u in voters:
            hit = 0.
            for j, (t, rx, ry) in enumerate(TABLE):
                sx, sy = FOOTPRINTS[t]
                if 0 <= x - (u[2] - rx) < sx and 0 <= y - (u[1] - ry) < sy:
                    hit += p[j, u[0], u[1], u[2]]
            free[u] = 1 - hit
        total = 0.
        for k, (t, rx, ry) in enumerate(TABLE):
            sx, sy = FOOTPRINTS[t]
            ax, ay = x - rx, y - ry
            term = p_all[k, z, y, x]
            for u in voters:
                shares = 0.
                if ingrid[k, y, x] and 0 <= u[2] - ax < sx and 0 <= u[1] - ay < sy:
                    shares = p[int(START[t]) + (u[1] - ay) * sx + (u[2] - ax), u[0], u[1], u[2]]
                term *= free[u] + shares
            total += term
        clean[(z, y, x)] = total
    feasible = np.zeros(shape.shape)
    for v in voxels:
        z, y, x = v
        for k, (t, rx, ry) in enumerate(TABLE):
            sx, sy = FOOTPRINTS[t]
            ax, ay = x - rx, y - ry
            if ax < 0 or ay < 0 or ax + sx > G or ay + sy > G:
                continue
            if shape[z, ay:ay + sy, ax:ax + sx].all():
                feasible[v] += p_all[k, z, y, x]
    # Dijkstra from the ground layer
    dist = {v: math.inf for v in voxels}
    heap = [(0., v) for v in dist if v[0] == 0]
    for _, v in heap:
        dist[v] = 0.
    heapq.heapify(heap)
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        z, y, x = v
        for w in ((z + 1, y, x), (z - 1, y, x), (z, y + 1, x), (z, y - 1, x), (z, y, x + 1), (z, y, x - 1)):
            if w not in dist:
                continue
            if w[0] != z:
                c = 0.
            else:
                agree = min(same.get((min(v, w), max(v, w)), 0.), 1.)
                c = -math.log(agree) / SCALE if agree > 0 else math.inf
            if d + c < dist[w]:
                dist[w] = d + c
                heapq.heappush(heap, (d + c, w))
    unbridged = seams = pairs = 0.
    for v in dist:
        z, y, x = v
        for w in ((z, y + 1, x), (z, y, x + 1)):
            if w not in dist:
                continue
            pairs += 1
            seam = 1 - min(same.get((v, w), 0.), 1.)
            factor = seam if z > 0 else 0.          # the baseplate bridges every seam of the ground layer
            for dz in (1, -1):
                a, b = (z + dz, *v[1:]), (z + dz, *w[1:])
                factor *= 1 - min(same.get((a, b), 0.), 1.) if a in dist and b in dist else 1.
            unbridged += factor
            seams += seam
    return dict(foreign=foreign[shape].sum() / n, brick=brick_nll[shape].sum() / SCALE / n,
                nll=sum(-math.log(c) for c in clean.values()) / SCALE / n,
                overlapped=sum(1 - c for c in clean.values()) / n,
                cover=sum(-math.log(feasible[v]) for v in voxels) / SCALE / n,
                infeasible=1 - feasible[shape].sum() / n, extra=claims[~shape].sum() / n, bricks=bricks,
                connectivity=sum(cap * (1 - math.exp(-d / cap)) for d in dist.values()) / n,
                ungrounded=sum(1 - math.exp(-d * SCALE) for d in dist.values()) / n,
                stability=unbridged / max(pairs, 1), seams=seams / max(pairs, 1))


@unittest.skipUnless(HAS_TORCH, 'PyTorch unavailable')
class StructuralTests(unittest.TestCase):
    def setUp(self):
        import torch
        from brickbybrick.structural.losses import VoteGeometry, structure_terms
        torch.manual_seed(0)
        torch.set_num_threads(2)
        self.torch = torch
        self.geometry = VoteGeometry()
        self.terms = lambda logits, shape, **kw: structure_terms(logits, shape, self.geometry, **kw)

    def hard(self, labels, mask, masked=True):
        torch = self.torch
        logits = torch.nn.functional.one_hot(torch.from_numpy(np.where(mask, labels, 0)), 85).movedim(-1, 0).float() * 50
        terms = self.terms(logits[None], torch.from_numpy(mask)[None], hard=True, masked=masked)
        return {k: float(v[0]) for k, v in terms.items()}, logits

    @staticmethod
    def inside(shape, label, z, y, x):
        """The brick that class `label` names at (z,y,x) lies inside the shape."""
        t, rx, ry = TABLE[label]
        sx, sy = FOOTPRINTS[t]
        ax, ay = x - rx, y - ry
        return ax >= 0 and ay >= 0 and ax + sx <= 20 and ay + sy <= 20 and bool(shape[z, ay:ay + sy, ax:ax + sx].all())

    def random_shape(self, rng, box=(3, 5, 6)):
        shape = np.zeros((20, 20, 20), dtype=bool)
        z0, y0, x0 = 0, int(rng.integers(0, 20 - box[1] + 1)), int(rng.integers(0, 20 - box[2] + 1))
        shape[z0:z0 + box[0], y0:y0 + box[1], x0:x0 + box[2]] = rng.random(box) < .75
        return shape

    def test_matches_brute_force_on_soft_votes(self):
        torch = self.torch
        rng = np.random.default_rng(0)
        for trial in range(6):
            # Include shapes on the grid border so out-of-grid votes are exercised.
            shape = self.random_shape(rng)
            if not shape[0].any():
                shape[0, shape.any(0)] = True
            logits = torch.from_numpy(rng.normal(0, 2.5 if trial % 2 else .5, (85, 20, 20, 20))).float()
            want = brute_force(torch.softmax(logits.double(), 0).numpy(), self.geometry.ingrid.numpy(), shape)
            for form in ('nll', 'brick', 'expected'):
                got = self.terms(logits[None], torch.from_numpy(shape)[None], overlap_form=form)
                expected = dict(want, overlap=want['foreign' if form == 'expected' else form])
                for key in ('overlap', 'foreign', 'overlapped', 'cover', 'infeasible', 'extra', 'bricks',
                            'connectivity', 'ungrounded', 'stability', 'seams'):
                    self.assertAlmostEqual(float(got[key][0]), expected[key], delta=2e-4 * max(1., abs(expected[key])),
                                           msg=f'{key} {form} trial {trial}')

    def test_hard_votes_match_the_brick_audit(self):
        torch = self.torch
        from brickbybrick.structural.losses import masked_votes
        from brickbybrick.common.shrink_bricks import shrink_bricks
        rng = np.random.default_rng(1)
        shrink_missing = 0
        for trial in range(8):
            shape = self.random_shape(rng, box=(3, 6, 6))
            labels = rng.integers(0, 85, shape.shape)
            n = shape.sum()
            # The decoder keeps a vote only if its brick lies inside the shape; any other becomes one stud.
            kept = np.array([[[self.inside(shape, labels[z, y, x], z, y, x) for x in range(20)] for y in range(20)]
                             for z in range(20)])
            for masked, votes in ((False, labels), (True, np.where(kept, labels, 0))):
                got, logits = self.hard(labels, shape, masked=masked)
                types = TABLE[votes][..., 0]
                offsets = np.stack([-TABLE[votes][..., 1], -TABLE[votes][..., 2], np.zeros_like(votes)]).astype(float)
                bricks, info, invalid = decode_votes(shape.astype(float), types, offsets)
                summary, _, arrays = audit_bricks(bricks, shape.astype(np.uint8))
                cover = arrays['coverage_count']
                own = np.ones(shape.shape, dtype=int)
                for record in invalid:  # rejected votes place no brick of their own
                    x, y, z = record['voxel_xyz']
                    own[z, y, x] = 0
                self.assertEqual(round(got['foreign'] * n), int((cover - own)[shape].sum()))
                self.assertEqual(round(got['overlapped'] * n), int(((cover - own) > 0)[shape].sum()))
                self.assertEqual(got['overlap'], got['overlapped'])
                self.assertEqual(round(got['extra'] * n), int(cover[~shape].sum()))
                self.assertEqual(round(got['bricks']), summary['brick_count'])
                self.assertEqual(round(got['infeasible'] * n), int((~kept)[shape].sum()))     # of the plain argmax
                self.assertEqual(round(got['singles'] * n), int((votes == 0)[shape].sum()))
                if masked:
                    # Masked votes cover the shape exactly, and the repair with filling keeps it that way.
                    np.testing.assert_array_equal(masked_votes(logits[None], torch.from_numpy(shape)[None],
                                                               self.geometry)[0].numpy()[shape], votes[shape])
                    self.assertEqual((got['cover'], got['extra'], len(invalid)), (0., 0., 0))
                    self.assertEqual(summary['missing_required_voxels'] + summary['extra_voxels_outside_reference'], 0)
                    self.assertEqual(got['overlapped'] == 0, summary['overlapping_brick_count'] == 0)
                    repaired = audit_bricks(shrink_bricks(bricks, fill=True)[0], shape.astype(np.uint8))[0]
                    self.assertEqual((repaired['missing_required_voxels'], repaired['extra_voxels_outside_reference'],
                                      repaired['overlap_voxel_count']), (0, 0, 0))
                    shrink_missing += audit_bricks(shrink_bricks(bricks)[0], shape.astype(np.uint8))[0]['missing_required_voxels']
        self.assertGreater(shrink_missing, 0)      # plain shrinking opens gaps that filling closes

    def test_overlap_likelihood_is_exact_for_independent_votes(self):
        # Enumerate every joint outcome of a few voxels that each choose among four classes, decode it
        # with the real decoder and count how often a brick the voxel did not vote for lands on it.
        torch = self.torch
        rng = np.random.default_rng(7)
        for trial in range(4):
            shape = np.zeros((20, 20, 20), dtype=bool)
            x0, y0 = (0, 0) if trial % 2 else (7, 9)                    # one case sits in the grid corner
            cells = [(0, y0, x0), (0, y0, x0 + 1), (0, y0, x0 + 2), (0, y0 + 1, x0), (0, y0 + 1, x0 + 1), (0, y0 + 2, x0 + 1)]
            for c in cells:
                shape[c] = True
            small = [k for k, (t, _, _) in enumerate(TABLE) if max(FOOTPRINTS[t]) <= 4]
            options = [rng.choice(small, 4, replace=False) for _ in cells]
            logits = np.full((85, 20, 20, 20), -200.)
            for c, ks in zip(cells, options):
                logits[(ks, *c)] = rng.normal(0, 1.5, 4)
            prob = [np.exp(logits[(ks, *c)]) / np.exp(logits[(ks, *c)]).sum() for c, ks in zip(cells, options)]
            clean = np.zeros(len(cells))
            for outcome in itertools.product(range(4), repeat=len(cells)):
                votes = np.zeros(shape.shape, dtype=np.int64)
                weight = 1.
                for c, ks, pr, i in zip(cells, options, prob, outcome):
                    votes[c] = ks[i]
                    weight *= pr[i]
                offsets = np.stack([-TABLE[votes][..., 1], -TABLE[votes][..., 2], np.zeros_like(votes)]).astype(float)
                bricks, _, invalid = decode_votes(shape.astype(float), TABLE[votes][..., 0], offsets)
                rejected = {tuple(r['voxel_xyz'][::-1]) for r in invalid}
                cover = np.zeros(shape.shape, dtype=int)
                for b in bricks:
                    cover[b['anchor_z'], b['anchor_y']:b['anchor_y'] + b['size_y'], b['anchor_x']:b['anchor_x'] + b['size_x']] += 1
                for i, c in enumerate(cells):
                    clean[i] += weight * (cover[c] - (c not in rejected) == 0)
            got = self.terms(torch.from_numpy(logits).float()[None], torch.from_numpy(shape)[None])
            self.assertAlmostEqual(float(got['overlapped'][0]), float((1 - clean).mean()), places=5)
            self.assertAlmostEqual(float(got['overlap'][0]), float(-np.log(clean).mean() / SCALE), places=5)
            self.assertGreater(float((1 - clean).mean()), .05)           # the cases do contain conflicts

    def test_a_split_vote_over_one_neighbour_is_charged_in_full(self):
        # A is half for the brick A+B and half for the brick A..D; B, C, D vote one stud. Whichever way A's
        # vote falls a foreign brick lands on B, so B is overlapped with certainty; C and D half the time.
        torch = self.torch
        shape = torch.zeros(1, 20, 20, 20, dtype=torch.bool)
        shape[0, 0, 0, :4] = True
        logits = torch.full((1, 85, 20, 20, 20), -30.)
        logits[0, int(START[2]), 0, 0, 0] = logits[0, int(START[4]), 0, 0, 0] = 0.    # 2x1 and 4x1, left cell
        logits[0, 0, 0, 0, 1:4] = 0.
        got = self.terms(logits, shape)
        self.assertAlmostEqual(float(got['overlapped'][0]), (0 + 1 + .5 + .5) / 4, places=5)
        self.assertGreater(float(got['overlap'][0]), 1 / 4)             # B alone costs more than one unit
        brick = self.terms(logits, shape, overlap_form='brick')
        self.assertLess(float(brick['overlap'][0]), .5 * float(got['overlap'][0]))    # the per-brick form lets it hedge

    def test_valid_layouts_cost_nothing_and_grounding_matches_audit(self):
        torch = self.torch
        rng = np.random.default_rng(2)
        wall = [(4, 1, 2, 3, 0), (4, 1, 6, 3, 0), (2, 1, 2, 3, 1), (4, 1, 4, 3, 1), (2, 1, 8, 3, 1),
                (4, 1, 2, 3, 2), (4, 1, 6, 3, 2)]
        labels, mask = labels_of(wall)
        got, logits = self.hard(labels, mask)
        for key in ('overlap', 'overlapped', 'foreign', 'cover', 'infeasible', 'extra', 'connectivity', 'ungrounded',
                    'stability'):
            self.assertEqual(got[key], 0., key)
        self.assertEqual(got['bricks'], len(wall))
        self.assertEqual(got['singles'], 0.)
        soft = self.terms(logits[None], torch.from_numpy(mask)[None])
        for form in ('nll', 'brick', 'expected'):
            soft = self.terms(logits[None], torch.from_numpy(mask)[None], overlap_form=form)
            for key in ('overlap', 'cover', 'connectivity', 'stability', 'overlapped', 'ungrounded'):
                self.assertLess(abs(float(soft[key][0])), 1e-5, key)
        # A table: two legs, a top made of two bricks whose seam nothing bridges, and a loose brick.
        table = [(1, 1, 2, 2, 0), (1, 1, 2, 2, 1), (1, 1, 9, 2, 0), (1, 1, 9, 2, 1),
                 (4, 1, 2, 2, 2), (4, 1, 6, 2, 2), (2, 1, 12, 2, 2)]
        labels, mask = labels_of(table)
        got, _ = self.hard(labels, mask)
        self.assertEqual(got['foreign'], 0.)
        self.assertEqual(round(got['ungrounded'] * mask.sum()), 2)      # the loose 2x1
        self.assertAlmostEqual(got['stability'], 1 / 8)                 # eight pairs, the top's one seam is unbridged
        # Two bricks side by side on the baseplate with nothing above: the baseplate holds both.
        got, _ = self.hard(*labels_of([(2, 2, 4, 4, 0), (2, 2, 6, 4, 0)]))
        self.assertEqual(got['stability'], 0.)
        self.assertAlmostEqual(got['seams'], 2 / 10, places=6)
        # The same pair one layer up, on two separate feet, is an unbridged seam.
        got, _ = self.hard(*labels_of([(2, 2, 4, 4, 0), (2, 2, 6, 4, 0), (2, 2, 4, 4, 1), (2, 2, 6, 4, 1)]))
        self.assertAlmostEqual(got['stability'], 2 / 20, places=6)
        # Random shapes packed greedily: the count of ungrounded voxels equals the audit's.
        for trial in range(6):
            shape = self.random_shape(rng, box=(5, 7, 7))
            bricks = pack_bricks(shape.astype(np.uint8))
            labels, mask = labels_of([(b['size_x'], b['size_y'], b['anchor_x'], b['anchor_y'], b['anchor_z'])
                                      for b in bricks])
            got, _ = self.hard(labels, mask)
            summary, detail, _ = audit_bricks(bricks, shape.astype(np.uint8))
            loose = sum(bricks[i]['size_x'] * bricks[i]['size_y'] for c in detail['components']
                        if not c['touches_baseplate'] for i in c['brick_ids'])
            self.assertEqual(got['foreign'], 0.)
            self.assertEqual(got['infeasible'], 0.)
            self.assertEqual(round(got['ungrounded'] * mask.sum()), loose)
            self.assertEqual(round(got['bricks']), len(bricks))

    def test_average_rule_counterexample_is_caught(self):
        # A votes AB, B votes BC, C votes 1x1: the decoder puts AB and BC on B.
        labels = np.zeros((20, 20, 20), dtype=np.int64)
        mask = np.zeros_like(labels, dtype=bool)
        mask[0, 0, :3] = True
        labels[0, 0, 0] = START[2]          # left cell of the 2x1 over A,B
        labels[0, 0, 1] = START[2]          # left cell of the 2x1 over B,C
        labels[0, 0, 2] = START[0]          # 1x1
        got, _ = self.hard(labels, mask)
        self.assertAlmostEqual(got['foreign'] * 3, 2., places=5)        # B and C each carry one foreign brick
        self.assertAlmostEqual(got['overlapped'] * 3, 2., places=5)

    def test_contested_voxel_makes_a_confident_brick_back_off(self):
        # Row u,v,w. u is sure of the brick u+v, w is sure of v+w, v is split between the two. One of the
        # outer voxels has to give way: the exact likelihood pushes it at full strength, while the
        # per-brick form leaves it with a gradient that vanishes with its confidence.
        torch = self.torch
        left, right = int(START[2]), int(START[2]) + 1          # the two cells of the 2x1 brick
        shape = torch.zeros(1, 20, 20, 20, dtype=torch.bool)
        shape[0, 0, 0, :3] = True
        grads = {}
        for form in ('nll', 'brick'):
            logits = torch.full((1, 85, 20, 20, 20), -20.)
            logits[0, left, 0, 0, 0] = 0.                       # u: left cell of u+v
            logits[0, right, 0, 0, 2] = 0.                      # w: right cell of v+w
            logits[0, right, 0, 0, 1] = logits[0, left, 0, 0, 1] = 0.   # v: half and half
            logits.requires_grad_()
            loss = self.terms(logits, shape, overlap_form=form)['overlap'].sum()
            grads[form], = torch.autograd.grad(loss, logits)
        push = {form: float(g[0, left, 0, 0, 0]) for form, g in grads.items()}     # > 0 lowers u's vote
        self.assertGreater(push['nll'], .5 / SCALE / 3 * .9)    # half a unit of the voxel's gradient budget
        self.assertLess(abs(push['brick']), push['nll'] * 1e-3)

    def test_gradients_are_finite_and_loss_runs(self):
        torch = self.torch
        from brickbybrick.structural.losses import StructuralJointLoss
        rng = np.random.default_rng(3)
        bricks = [(2, 4, 3, 5, 0), (2, 2, 3, 5, 1), (1, 1, 19, 19, 0)]
        d = encode(bricks)
        batch = {k: torch.from_numpy(d[k].copy())[None] for k in ('input', 'occupancy', 'brick_type', 'valid_mask')}
        batch['occupancy'] = batch['occupancy'].float()
        batch['joint_class'] = torch.from_numpy(encode_joint(d['brick_type'], d['anchor_offset'], d['valid_mask']))[None]
        for scale in (.1, 3., 60., 400.):   # from 60 on the softmax is saturated in float32
            logits = torch.from_numpy(rng.normal(0, scale, (1, 85, 20, 20, 20))).float().requires_grad_()
            occupancy = torch.zeros(1, 1, 20, 20, 20, requires_grad=True)
            for form in ('nll', 'brick', 'expected'):
                criterion = StructuralJointLoss(joint_weight=.3, overlap_form=form)
                parts = criterion(dict(occupancy=occupancy, joint_logits=logits), batch)
                grad, = torch.autograd.grad(parts['total'], logits)
                self.assertTrue(torch.isfinite(parts['total']) and torch.isfinite(grad).all(), (scale, form))
                self.assertTrue(all(torch.isfinite(v) for v in parts.values()))
                self.assertEqual(float(grad[:, :, 5:].abs().sum()), 0.)   # empty layers get no gradient
                hard = criterion.hard_metrics(dict(joint_logits=logits), batch)
                self.assertEqual(hard['voxels'], float(d['valid_mask'].sum()))
                # A schedule multiplier rescales one term of the total and nothing else.
                half = criterion(dict(occupancy=occupancy, joint_logits=logits), batch, scale=dict(stability=.5))
                self.assertAlmostEqual(float(parts['total'] - half['total']),
                                       .5 * criterion.weights['stability'] * float(parts['stability']), places=4)
        # A cross-entropy control: the structural terms are reported but carry no gradient.
        from brickbybrick.joint.losses import JointVoxelLoss
        control = StructuralJointLoss(occupancy_weight=.1, joint_weight=1., overlap_weight=0., cover_weight=0.,
                                      connectivity_weight=0., stability_weight=0.)
        parts = control(dict(occupancy=occupancy, joint_logits=logits), batch)
        want = JointVoxelLoss(.1, 1.)(dict(occupancy=occupancy, joint_logits=logits,
                                           brick_type=None), dict(batch, brick_type=batch['brick_type'].long()))['total']
        self.assertAlmostEqual(float(parts['total']), float(want), places=4)
        self.assertFalse(parts['overlap'].requires_grad)
        for bad in (dict(overlap_form='mean'), dict(connectivity_cap=.2), dict(connectivity_cap=math.inf), dict(eps=.5)):
            with self.assertRaises(ValueError):
                StructuralJointLoss(**bad)

    def test_plane_symmetries_keep_labels_consistent_and_the_loss_invariant(self):
        torch = self.torch
        from brickbybrick.joint.augment import PERMUTATIONS, SYMMETRIES, augment_batch, transform_plane
        rng = np.random.default_rng(5)
        bricks = [(2, 4, 3, 5, 0), (4, 2, 3, 5, 1), (1, 8, 0, 0, 0), (6, 1, 10, 12, 2), (1, 1, 19, 19, 0), (2, 6, 7, 11, 0)]
        d = encode(bricks)
        labels = encode_joint(d['brick_type'], d['anchor_offset'], d['valid_mask'])
        logits = torch.from_numpy(rng.normal(0, 2, (1, 85, 20, 20, 20))).float()
        shape = torch.from_numpy(d['valid_mask'])[None]
        base = self.terms(logits, shape)
        for (transpose, flip_x, flip_y), perm in zip(SYMMETRIES, PERMUTATIONS):
            moved = []
            for sx, sy, x, y, z in bricks:
                if transpose:
                    sx, sy, x, y = sy, sx, y, x
                if flip_x:
                    x = 20 - x - sx
                if flip_y:
                    y = 20 - y - sy
                moved.append((sx, sy, x, y, z))
            want, want_mask = labels_of(moved)
            got = transform_plane(torch.from_numpy(labels), transpose, flip_x, flip_y)
            got = torch.where(got >= 0, perm[got.clamp_min(0)], got)
            np.testing.assert_array_equal(got.numpy(), want)
            self.assertEqual(sorted(perm.tolist()), list(range(85)))
            # The loss of the transformed votes on the transformed shape is unchanged.
            turned = transform_plane(logits, transpose, flip_x, flip_y)
            turned = turned[:, torch.argsort(perm)]          # channel perm[k] now holds what class k held
            terms = self.terms(turned, torch.from_numpy(want_mask)[None])
            for key in ('overlap', 'foreign', 'overlapped', 'cover', 'connectivity', 'ungrounded', 'stability', 'bricks'):
                self.assertAlmostEqual(float(terms[key][0]), float(base[key][0]), delta=1e-4 * max(1., float(base[key][0])), msg=key)
        batch = {k: torch.from_numpy(d[k].copy())[None].repeat(16, *[1] * d[k].ndim)
                 for k in ('input', 'occupancy', 'brick_type', 'anchor_offset', 'valid_mask')}
        batch['joint_class'] = torch.from_numpy(labels)[None].repeat(16, 1, 1, 1)
        out = augment_batch(batch, torch.Generator().manual_seed(0))
        self.assertGreater(len({tuple(x.flatten().tolist()) for x in out['joint_class']}), 3)
        for i in range(16):
            mask = out['valid_mask'][i].numpy()
            np.testing.assert_array_equal(out['occupancy'][i, 0].numpy() > 0, mask)
            np.testing.assert_array_equal(out['input'][i, 0].numpy() > 0, mask)
            np.testing.assert_array_equal(encode_joint(out['brick_type'][i].numpy(), out['anchor_offset'][i].numpy(), mask),
                                          out['joint_class'][i].numpy())

    def test_refinement_lowers_the_violations_of_one_prediction(self):
        torch = self.torch
        from brickbybrick.structural.losses import refine_votes
        shape = torch.zeros(1, 20, 20, 20, dtype=torch.bool)
        shape[0, :3, 4:8, 5:11] = True
        logits = torch.randn(1, 85, 32, 32, 32)             # the padded grid is cropped
        before = self.terms(logits, shape, hard=True)
        refined = refine_votes(logits, shape, self.geometry, steps=80)
        after = self.terms(refined, shape, hard=True)
        self.assertEqual(refined.shape, (1, 85, 20, 20, 20))
        self.assertFalse(refined.requires_grad)
        self.assertGreater(float(before['overlapped']), .5)
        self.assertLess(float(after['overlapped']), .2 * float(before['overlapped']))
        self.assertLess(float(after['infeasible']), .02)
        self.assertEqual(float(after['ungrounded']), 0.)    # a solid block: every column reaches the ground

    def test_padded_grid_is_cropped(self):
        torch = self.torch
        d = encode([(2, 2, 0, 0, 0)], 32)
        logits = torch.randn(1, 85, 32, 32, 32)
        shape = torch.from_numpy(d['valid_mask'])[None]
        a = self.terms(logits, shape)
        b = self.terms(logits[:, :, :20, :20, :20], shape[:, :20, :20, :20])
        for key in a:
            self.assertEqual(float(a[key][0]), float(b[key][0]))


@unittest.skipUnless(HAS_TORCH, 'PyTorch unavailable')
class TrainerTests(unittest.TestCase):
    def test_warm_start_resume_and_joint_tool_compatibility(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        import torch
        from brickbybrick.joint.losses import JointVoxelLoss
        from brickbybrick.joint.model import JointBrickUNet
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)

            def run(*args):
                r = subprocess.run([sys.executable, *map(str, args)], cwd=repo, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                return r.stdout

            run('tests/make_smoke_data.py', '--out', root / 'smoke')
            common = ('--data', root / 'smoke/prepared', '--batch-size', 2, '--workers', 0, '--device', 'cpu',
                      '--precision', 'fp32', '--wandb-mode', 'disabled', '--log-every', 1)
            tiny = ('--base-channels', 4, '--blocks-per-stage', 1, '--dropout', 0)
            # From scratch, with the reference cross-entropy switched on as well.
            run('-m', 'brickbybrick.structural.train', *common, *tiny, '--run-dir', root / 'scratch', '--epochs', 1,
                '--max-train-batches', 2, '--joint-weight', .5)
            # Warm start from that checkpoint, then resume it for one more epoch.
            out = run('-m', 'brickbybrick.structural.train', *common, '--run-dir', root / 'tuned', '--epochs', 2,
                      '--init-from', root / 'scratch/last.pt', '--max-train-batches', 2, '--overlap-form', 'expected',
                      '--preference-final-scale', .2)
            self.assertIn('Epoch 0 (start)', out)
            self.assertIn('Epoch 2:', out)
            out = run('-m', 'brickbybrick.structural.train', '--data', root / 'smoke/prepared', '--workers', 0, '--device', 'cpu',
                      '--wandb-mode', 'disabled', '--resume', root / 'tuned/last.pt')
            self.assertIn('already complete', out)
            cp = torch.load(root / 'tuned/best.pt', map_location='cpu', weights_only=False)
            self.assertEqual(cp['representation'], 'joint85_v1')
            self.assertEqual(cp['model_config']['base_channels'], 4)        # architecture taken from --init-from
            self.assertEqual(cp['structural_config']['overlap_form'], 'expected')
            JointBrickUNet(**cp['model_config']).load_state_dict(cp['model'])
            JointVoxelLoss(**cp['loss_config'])
            rows = [__import__('json').loads(line) for line in (root / 'tuned/metrics.jsonl').read_text().splitlines()]
            self.assertEqual([r['epoch'] for r in rows], [0, 1, 2])
            self.assertIn('val/hard_overlapped_voxel_fraction', rows[0])
            # The real decode + repair + audit runs every epoch and picks best.pt. The masked+fill
            # decoder always yields a complete overlap-free cover, so its valid rate equals its grounded rate.
            for row in rows:
                self.assertAlmostEqual(row['val/pipeline_invalid_structures'], 1 - row['val/pipeline_valid_structures'])
                self.assertEqual(row['val/pipeline_mask_valid_structures'], row['val/pipeline_mask_grounded_structures'])
                self.assertLessEqual(row['val/pipeline_valid_structures'], row['val/pipeline_complete_structures'])
            self.assertEqual(cp['config']['select_metric'], 'pipeline_invalid_structures')
            self.assertEqual(cp['best_val'], min(r['val/pipeline_invalid_structures'] for r in rows))
            self.assertEqual(rows[1]['train/preference_scale'], 1.)        # decays from 1 at the first step
            self.assertLess(rows[2]['train/preference_scale'], 1.)


if __name__ == '__main__':
    unittest.main()
