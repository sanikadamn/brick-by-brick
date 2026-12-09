import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from brickbybrick.core import FOOTPRINTS

try:
    from baselines.brickgpt import pack_brickgpt
    from brickbybrick.common.brick_audit import audit_bricks
    pack_brickgpt(np.ones((1, 1, 1), np.uint8), stage='greedy')
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


def coverage(bricks, shape):
    counts = np.zeros(shape, np.int32)
    for b in bricks:
        assert (b['size_x'], b['size_y']) in FOOTPRINTS
        assert FOOTPRINTS[b['type_id']] == (b['size_x'], b['size_y'])
        z, y, x = b['anchor_z'], b['anchor_y'], b['anchor_x']
        counts[z, y:y + b['size_y'], x:x + b['size_x']] += 1
    return counts


@unittest.skipUnless(AVAILABLE, 'networkx/gurobipy not importable')
class BrickGPTBaselineTest(unittest.TestCase):
    def shapes(self):
        rng = np.random.default_rng(0)
        solid = np.zeros((20, 20, 20), np.uint8)
        solid[:6, 3:15, 2:11] = 1
        table = np.zeros((20, 20, 20), np.uint8)
        table[:5, 2:4, 2:4] = table[:5, 2:4, 12:14] = 1
        table[:5, 12:14, 2:4] = table[:5, 12:14, 12:14] = 1
        table[5, 2:14, 2:14] = 1
        noisy = (rng.random((20, 20, 20)) > .5).astype(np.uint8)
        return dict(solid=solid, table=table, noisy=noisy)

    def test_every_stage_covers_each_voxel_exactly_once(self):
        for name, occ in self.shapes().items():
            for stage in ('greedy', 'connectivity'):
                bricks, info = pack_brickgpt(occ, stage=stage)
                self.assertTrue(np.array_equal(coverage(bricks, occ.shape), occ.astype(int)), (name, stage))
                self.assertEqual([b['id'] for b in bricks], list(range(len(bricks))))
                stats, _, _ = audit_bricks(bricks, occ)
                self.assertEqual(stats['stud_connected_components'], info['stud_components'], (name, stage))

    def test_axis_order_matches_project_convention(self):
        # One row along X at a single (z,y): must come back as an 8x1 brick along size_x.
        occ = np.zeros((20, 20, 20), np.uint8)
        occ[0, 5, 3:11] = 1
        bricks, _ = pack_brickgpt(occ, stage='greedy')
        self.assertEqual(len(bricks), 1)
        b = bricks[0]
        self.assertEqual((b['size_x'], b['size_y'], b['anchor_x'], b['anchor_y'], b['anchor_z']), (8, 1, 3, 5, 0))

    def test_connectivity_stage_never_worse_than_greedy(self):
        for name, occ in self.shapes().items():
            _, g = pack_brickgpt(occ, stage='greedy')
            _, c = pack_brickgpt(occ, stage='connectivity')
            self.assertLessEqual(c['stud_components'], g['stud_components'], name)
            self.assertGreaterEqual(c['stud_components'], c['min_components_possible'], name)

    def test_deterministic_for_fixed_seed(self):
        occ = self.shapes()['table']
        self.assertEqual(pack_brickgpt(occ, seed=7)[0], pack_brickgpt(occ, seed=7)[0])

    def test_rejects_nonbinary(self):
        with self.assertRaises(ValueError):
            pack_brickgpt(np.full((2, 2, 2), 2))


if __name__ == '__main__':
    unittest.main()
