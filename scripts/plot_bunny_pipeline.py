"""Plot the mesh, occupancy, and audited brick geometry of a bunny experiment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--branch', default='direct')
parser.add_argument('--title', default=None, help='Label the checkpoint used in the figure')
args = parser.parse_args()
root, branch = args.root, args.branch
mesh = trimesh.load_mesh(root / branch / 'object.ply')
grid = np.load(root / branch / 'voxels.npz')['input'][0].astype(bool)
raw = json.loads((root / f'{branch}_audit' / 'report.json').read_text())['summary']
repair = json.loads((root / f'{branch}_repaired' / 'repair_report.json').read_text())['after']
bricks = json.loads((root / f'{branch}_repaired' / 'bricks.json').read_text())
fig = plt.figure(figsize=(16, 5), layout='constrained')
axes = [fig.add_subplot(1, 3, i + 1, projection='3d') for i in range(3)]
triangles = mesh.triangles / [7.8, 7.8, 9.6]
light = np.array([-0.4, -0.7, 0.6])
light /= np.linalg.norm(light)
brightness = .4 + .55 * np.maximum(0, mesh.face_normals @ light)
axes[0].add_collection3d(Poly3DCollection(triangles, facecolor=np.repeat(brightness[:, None], 3, axis=1), linewidth=0))
axes[0].set_title('Repaired Stanford bunny mesh' if branch == 'direct' else 'VGGT reconstructed mesh')
axes[1].voxels(grid.transpose(2, 1, 0), facecolors='#669db5', edgecolor='#374750', linewidth=.15)
axes[1].set_title(f'Model input: {grid.sum()} occupied cells')
palette = plt.get_cmap('tab20')
for i, b in enumerate(bricks):
    size = np.array([b['size_x'], b['size_y'], 1.]) - .035
    box = trimesh.creation.box(extents=size)
    box.apply_translation(np.array([b['anchor_x'], b['anchor_y'], b['anchor_z']]) + size / 2 + .0175)
    axes[2].add_collection3d(Poly3DCollection(box.triangles, facecolor=palette(i % 20),
                                          edgecolor='#333333', linewidth=.15))
axes[2].set_title(f"After overlap repair: {repair['brick_count']} bricks\n"
                  f"{repair['stud_connected_components']} disconnected groups")
for ax in axes:
    ax.set(xlim=(0, 20), ylim=(0, 20), zlim=(0, 20), xlabel='X', ylabel='Y', zlabel='Z')
    ax.set_box_aspect((1, 1, 9.6/7.8))
    ax.view_init(elev=16, azim=-65)
fig.suptitle(f"{args.title or branch}: raw predictions had {raw['overlapping_brick_count']}/{raw['brick_count']} overlapping bricks. "
             'Repair removes overlaps but does not ensure buildability.\n'
             + ('Input: 8 synthetic bunny images → VGGT reconstruction; render source: Stanford University Computer Graphics Laboratory'
                if branch == 'vggt' else 'Source mesh: Stanford University Computer Graphics Laboratory'), fontsize=11)
fig.savefig(root / f'{branch}_pipeline.png', dpi=150)
