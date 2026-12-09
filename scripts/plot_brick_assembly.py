"""Render decoded bricks with studs and Matplotlib axes in physical units."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brickbybrick.reconstruct.colors import size_color

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from depth_render import save_depth_render

COLORS = ('#ed6b57', '#efad43', '#508bc7', '#55a98e', '#da7850', '#9c7cc0')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bricks', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--azimuth', type=float, default=-55)
    parser.add_argument('--elevation', type=float, default=28)
    parser.add_argument('--color', default=None, help='Optional uniform color; default uses the SVG brick palette')
    parser.add_argument('--color-by', choices=('position', 'size'), default='position')
    parser.add_argument('--no-studs', action='store_true')
    args = parser.parse_args()
    bricks = json.loads(args.bricks.read_text())
    occupied = {(x, y, b['anchor_z']) for b in bricks
                for x in range(b['anchor_x'], b['anchor_x'] + b['size_x'])
                for y in range(b['anchor_y'], b['anchor_y'] + b['size_y'])}
    faces = []
    colors = []
    units = np.array([7.8, 7.8, 9.6])
    for b in bricks:
        x, y, z = (b[f'anchor_{axis}'] for axis in 'xyz')
        color = args.color or (size_color(b['size_x'], b['size_y']) if args.color_by == 'size' else COLORS[(x + 2 * y + 3 * z) % len(COLORS)])
        sx, sy = b['size_x'], b['size_y']
        # Use full cell bounds so adjacent brick bodies touch.
        lo = np.array([x, y, z], dtype=float)
        hi = np.array([x + sx, y + sy, z + 1], dtype=float)
        vertices = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]],
                             [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                             [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
                             [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]]) * units
        faces.extend(vertices[list(indices)] for indices in
                     [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                      (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        colors.extend([color] * 6)
        if args.no_studs:
            continue
        angles = np.arange(20) * 2 * np.pi / 20
        for xx in range(x, x + sx):
            for yy in range(y, y + sy):
                if (xx, yy, z + 1) in occupied:
                    continue
                bottom = np.column_stack([xx + .5 + .30 * np.cos(angles),
                                          yy + .5 + .30 * np.sin(angles),
                                          np.full(20, hi[2])]) * units
                top = bottom + [0, 0, 1.7]
                faces.append(top)
                faces.extend(np.array([bottom[i], bottom[(i+1) % 20],
                                       top[(i+1) % 20], top[i]]) for i in range(20))
                colors.extend([color] * 21)
    fig = plt.figure(figsize=(7, 7.5), facecolor='white')
    ax = fig.add_subplot(projection='3d')
    ax.set(xlim=(0, 156), ylim=(0, 156), zlim=(0, 180),
           xlabel='X (mm)', ylabel='Y (mm)', zlabel='Z (mm)')
    ax.set_box_aspect((156, 156, 180))
    ax.view_init(elev=args.elevation, azim=args.azimuth)
    ax.set_proj_type('ortho')
    ax.tick_params(labelsize=8, pad=1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((.96, .96, .96, 1))
        axis._axinfo['grid'].update(color=(.72, .72, .72, 1), linewidth=.45)
    fig.subplots_adjust(left=0, right=.94, bottom=.04, top=1)
    save_depth_render(ax, faces, colors, args.out)
    plt.close(fig)


if __name__ == '__main__':
    main()
