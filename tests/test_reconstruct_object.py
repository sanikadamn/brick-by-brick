"""Geometry regression checks for the optional photo-reconstruction environment."""
import unittest
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    import trimesh
    import rtree
    from skimage.measure import marching_cubes
    from brickbybrick.reconstruct.object import BRICK_MM, fit_and_voxelize, reconstruct
except ImportError:
    trimesh = None


@unittest.skipIf(trimesh is None, "requires reconstruction dependencies")
class ReconstructionTests(unittest.TestCase):

    def test_mesh_cli_rotates_y_up_and_saves_model_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mesh = trimesh.creation.box(extents=[7.8 * 8, 9.6 * 2, 7.8 * 4])
            mesh.export(root / 'input.ply')
            result = subprocess.run([sys.executable, '-m', 'brickbybrick.reconstruct.voxelize_mesh',
                                     '--mesh', str(root / 'input.ply'), '--up', 'y',
                                     '--out', str(root / 'output')],
                                    cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with np.load(root / 'output' / 'voxels.npz') as saved:
                expected = np.zeros((1, 20, 20, 20), dtype=np.uint8)
                expected[:, :5, 5:15, :] = 1
                np.testing.assert_array_equal(saved['input'], expected)
            self.assertTrue((root / 'output' / 'preparation.json').exists())

    def test_anisotropic_cells_and_ground_alignment(self):
        # A body eight studs wide, four deep, and two layers high scales to 20x10x5.
        mesh = trimesh.creation.box(extents=BRICK_MM * [8, 4, 2])
        mesh.apply_translation([13, -21, 7])
        fitted, grid = fit_and_voxelize(mesh)
        expected = np.zeros((1, 20, 20, 20), dtype=np.uint8)
        expected[:, :5, 5:15, :] = 1
        np.testing.assert_array_equal(grid, expected)
        np.testing.assert_allclose(fitted.extents, BRICK_MM * [20, 10, 5])

    def test_mesh_from_opposing_sphere_depth_maps(self):
        size = 64
        y, x = np.indices((size, size))
        k = np.array([[60., 0, 31.5], [0, 60., 31.5], [0, 0, 1]])
        rays = np.stack(((x-31.5)/60, (y-31.5)/60, np.ones_like(x)), axis=-1)
        a = (rays**2).sum(axis=-1)
        discriminant = 9 - 8*a
        mask = discriminant > 0
        depth = (3 - np.sqrt(np.maximum(discriminant, 0))) / a
        poses = []
        for angle in np.arange(4)*np.pi/2:
            direction = np.array([np.cos(angle), np.sin(angle), 0.])
            rotation = np.array([np.cross([0, 0, 1], direction), [0, 0, -1], -direction])
            poses.append(np.column_stack([rotation, [0, 0, 3]]))
        mesh = reconstruct([depth]*4, [np.ones_like(depth)]*4, np.array(poses),
                           [k]*4, [mask]*4, 40)
        self.assertTrue(mesh.is_watertight)
        np.testing.assert_allclose(mesh.extents, [2]*3, atol=.35)
