import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from brickbybrick.core import FOOTPRINTS, TYPE_TO_ID
from brickbybrick.common.brick_audit import audit_bricks
from brickbybrick.common.shrink_bricks import shrink_bricks, validate_bricks, sequential


def brick(i, sx, sy, x, y, z=0, votes=1):
    return dict(id=i, type_id=TYPE_TO_ID[(sx, sy)], size_x=sx, size_y=sy,
                size_z=1, anchor_x=x, anchor_y=y, anchor_z=z, votes=votes)


def union(bricks):
    return audit_bricks(sequential(bricks), np.zeros((20, 20, 20)))[2]['assembled_occupancy']


class ShrinkTests(unittest.TestCase):
    def test_nonoverlap_unchanged_and_input_unmodified(self):
        src = [brick(3, 2, 4, 0, 0), brick(9, 2, 4, 0, 0, 1)]
        snapshot = json.dumps(src)
        result, changes = shrink_bricks(src)
        self.assertTrue(all(c['action'] == 'unchanged' for c in changes))
        np.testing.assert_array_equal(union(src), union(result))
        self.assertEqual(json.dumps(src), snapshot)
        self.assertEqual([b['source_id'] for b in result], [3, 9])

    def test_shrink_right_edge_preserves_union(self):
        src = [brick(0, 2, 2, 2, 0), brick(1, 4, 2, 0, 0)]
        result, changes = shrink_bricks(src, priority='input')
        self.assertEqual((result[1]['size_x'], result[1]['size_y']), (2, 2))
        self.assertEqual(result[1]['anchor_x'], 0)
        self.assertEqual(changes[1]['action'], 'shrunk')
        np.testing.assert_array_equal(union(src), union(result))

    def test_shrink_left_edge_moves_anchor(self):
        src = [brick(0, 2, 2, 0, 0), brick(1, 4, 2, 0, 0)]
        result, _ = shrink_bricks(src, priority='input')
        self.assertEqual((result[1]['size_x'], result[1]['anchor_x']), (2, 2))
        np.testing.assert_array_equal(union(src), union(result))
        fixed, changes = shrink_bricks(src, priority='input', anchor_mode='fixed')
        self.assertEqual(len(fixed), 1)
        self.assertEqual(changes[1]['action'], 'dropped')

    def test_unavailable_three_stud_length_is_not_invented(self):
        src = [brick(0, 1, 1, 3, 0), brick(1, 4, 1, 0, 0)]
        result, _ = shrink_bricks(src, priority='input')
        self.assertEqual(result[1]['size_x'], 2)
        self.assertEqual(int((union(src) & ~union(result)).sum()), 1)

    def test_single_rectangle_can_leave_holes(self):
        src = [brick(0, 1, 2, 1, 0), brick(1, 4, 2, 0, 0)]
        result, _ = shrink_bricks(src, priority='input')
        self.assertEqual((result[1]['size_x'], result[1]['anchor_x']), (2, 2))
        self.assertEqual(int((union(src) & ~union(result)).sum()), 2)

    def test_fully_covered_drop_and_strict_failure(self):
        src = [brick(0, 1, 1, 0, 0), brick(1, 1, 1, 0, 0)]
        result, changes = shrink_bricks(src)
        self.assertEqual(len(result), 1)
        self.assertEqual(changes[1]['action'], 'dropped')
        with self.assertRaisesRegex(ValueError, 'greedy failure'):
            shrink_bricks(src, on_unfit='error')

    def test_votes_and_largest_priority(self):
        src = [brick(0, 2, 2, 0, 0, votes=1), brick(1, 1, 1, 0, 0, votes=10)]
        result, _ = shrink_bricks(src, priority='votes')
        self.assertEqual(result[0]['source_id'], 1)
        result, _ = shrink_bricks(src, priority='largest')
        self.assertEqual(result[0]['source_id'], 0)

    def test_all_supported_sizes_and_types(self):
        for sx, sy in FOOTPRINTS:
            result, changes = shrink_bricks([brick(0, sx, sy, 0, 0)])
            self.assertEqual(result[0]['type_id'], TYPE_TO_ID[(sx, sy)])
            self.assertEqual(changes[0]['action'], 'unchanged')

    def test_rejects_bad_geometry_or_metadata(self):
        original = brick(0, 2, 2, 0, 0)
        for patch in ({'size_x': 3}, {'size_z': 2}, {'anchor_x': 19},
                      {'anchor_x': .5}, {'type_id': 0}, {'votes': float('nan')}):
            with self.assertRaises(ValueError):
                validate_bricks([dict(original, **patch)])
        with self.assertRaises(ValueError):
            validate_bricks([original, original])

    def test_empty(self):
        self.assertEqual(shrink_bricks([]), ([], []))

    def test_randomized_invariants_and_determinism(self):
        rng = np.random.default_rng(123)
        for mode in ('contained', 'fixed'):
            for priority in ('input', 'votes', 'largest'):
                src = []
                for i in range(50):
                    sx, sy = FOOTPRINTS[int(rng.integers(len(FOOTPRINTS)))]
                    src.append(brick(i, sx, sy, int(rng.integers(7)), int(rng.integers(7)),
                                     int(rng.integers(2)), int(rng.integers(1, 10))))
                result, changes = shrink_bricks(src, priority, mode)
                self.assertEqual((result, changes), shrink_bricks(src, priority, mode))
                original_union = union(src)
                report, _, arrays = audit_bricks(result, original_union)
                self.assertEqual(report['overlap_voxel_count'], 0)
                self.assertFalse((arrays['assembled_occupancy'] & ~original_union).any())
                for b in result:
                    old = src[b['source_id']]
                    self.assertEqual(b['anchor_z'], old['anchor_z'])
                    self.assertGreaterEqual(b['anchor_x'], old['anchor_x'])
                    self.assertGreaterEqual(b['anchor_y'], old['anchor_y'])
                    self.assertLessEqual(b['anchor_x'] + b['size_x'], old['anchor_x'] + old['size_x'])
                    self.assertLessEqual(b['anchor_y'] + b['size_y'], old['anchor_y'] + old['size_y'])
                    self.assertEqual(b['type_id'], TYPE_TO_ID[(b['size_x'], b['size_y'])])
                    if mode == 'fixed':
                        self.assertEqual(b['anchor_x'], old['anchor_x'])
                        self.assertEqual(b['anchor_y'], old['anchor_y'])

    def test_cli_roundtrip_and_strict_no_partial_output(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'bricks.json'
            src.write_text(json.dumps([brick(0, 1, 1, 0, 0), brick(1, 1, 1, 0, 0)]))
            out = root / 'strict'
            command = [sys.executable, '-m', 'brickbybrick.common.shrink_bricks',
                       '--bricks', str(src), '--out', str(out), '--no-plot']
            failed = subprocess.run(command + ['--on-unfit', 'error'], cwd=repo, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(out.exists())
            completed = subprocess.run(command, cwd=repo, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((out / 'repair_report.json').read_text())
            self.assertEqual(report['after']['overlap_voxel_count'], 0)
            self.assertEqual(report['repair']['dropped_bricks'], 1)
            self.assertEqual(report['repair']['lost_union_voxels'], 0)
            self.assertEqual(len(json.loads((out / 'bricks.json').read_text())), 1)
            with np.load(out / 'audit_arrays.npz') as arrays:
                self.assertEqual(int(arrays['coverage_count'].max()), 1)


if __name__ == '__main__':
    unittest.main()
