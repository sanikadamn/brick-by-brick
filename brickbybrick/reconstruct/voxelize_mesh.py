"""Convert a mesh to the brick model's occupancy grid, recording any repairs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from brickbybrick.reconstruct.object import BRICK_MM, fit_and_voxelize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--up', choices=['y', 'z'], default='z')
    parser.add_argument('--repair', action='store_true', help='Close holes with MeshFix on a copy')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output directory')
    mesh = trimesh.load_mesh(args.mesh, process=True)
    before = dict(vertices=len(mesh.vertices), faces=len(mesh.faces), watertight=bool(mesh.is_watertight))
    if args.up == 'y':
        # Proper rotation: original Y becomes Z, original Z becomes -Y.
        mesh.vertices = mesh.vertices @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).T
    repaired = False
    if not mesh.is_watertight and args.repair:
        from pymeshfix import clean_from_arrays
        vertices, faces = clean_from_arrays(np.ascontiguousarray(mesh.vertices, dtype=np.float64),
                                           np.ascontiguousarray(mesh.faces, dtype=np.int32))
        mesh = trimesh.Trimesh(vertices, faces, process=True)
        repaired = True
    fitted, occupancy = fit_and_voxelize(mesh)
    args.out.mkdir(parents=True)
    fitted.export(args.out / 'object.ply')
    np.savez_compressed(args.out / 'voxels.npz', input=occupancy,
                        voxel_size_mm_xyz=BRICK_MM, origin_mm_xyz=np.zeros(3))
    report = dict(source=str(args.mesh.resolve()), source_sha256=hashlib.sha256(args.mesh.read_bytes()).hexdigest(),
                  original_up=args.up, before=before, meshfix_applied=repaired,
                  after=dict(vertices=len(fitted.vertices), faces=len(fitted.faces),
                             watertight=bool(fitted.is_watertight)),
                  voxel_shape=list(occupancy.shape), occupied_cells=int(occupancy.sum()),
                  voxel_size_mm_xyz=BRICK_MM.tolist(),
                  source_credit='Stanford University Computer Graphics Laboratory' if 'bun' in args.mesh.name else None)
    (args.out / 'preparation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
