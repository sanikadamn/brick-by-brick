"""Build-order post-process for grounded brick assemblies.

Every brick spans a single layer, so a grounded assembly (every brick has a
stud path to the baseplate) admits a valid bottom-up build order: sort by
height and each brick lands on the baseplate or on bricks already placed. This
module derives that order, splits it into N visual stages, and renders the
cumulative assembly with a fixed camera so bricks appear to drop into place.

Usage:
    python scripts/assembly_order.py --bricks bunny_packed.json --out out_dir
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brickbybrick.reconstruct.render import SIZE_COLORS  # noqa: E402


def cells_of(brick):
    x, y, z = brick["anchor_x"], brick["anchor_y"], brick["anchor_z"]
    for dx in range(brick["size_x"]):
        for dy in range(brick["size_y"]):
            yield (x + dx, y + dy, z)


def grounded_subset(bricks):
    """Drop bricks with no stud path to the baseplate (bottom-up sweep)."""
    owner = {}
    for i, b in enumerate(bricks):
        for c in cells_of(b):
            owner[c] = i
    grounded = set()
    for i in sorted(range(len(bricks)), key=lambda j: bricks[j]["anchor_z"]):
        b = bricks[i]
        z = b["anchor_z"]
        if z == 0 or any(owner.get((x, y, z - 1)) in grounded for x, y, z in cells_of(b)):
            grounded.add(i)
    return [b for i, b in enumerate(bricks) if i in grounded]


def build_stages(bricks, n_stages=5):
    """Order by height and split into n_stages count-balanced layer bands."""
    order = sorted(bricks, key=lambda b: (b["anchor_z"], b["anchor_y"], b["anchor_x"]))
    layers = sorted({b["anchor_z"] for b in order})
    per_layer = {z: sum(b["anchor_z"] == z for b in order) for z in layers}
    target = len(order) / n_stages
    stages, cur, cum = [], [], 0
    bound = target
    for z in layers:
        cur.append(z)
        cum += per_layer[z]
        if cum >= bound and len(stages) < n_stages - 1:
            stages.append(set(cur))
            cur = []
            bound += target
    stages.append(set(cur))
    groups = [[b for b in order if b["anchor_z"] in zs] for zs in stages]
    return groups


def color_by_size(brick):
    return SIZE_COLORS[tuple(sorted((brick["size_x"], brick["size_y"])))]


def render(shown, bbox, out, elev=20, azim=-72, color=color_by_size, dpi=200):
    (X, Y, Z) = bbox
    filled = np.zeros((X, Y, Z), dtype=bool)
    colors = np.zeros((X, Y, Z, 4), dtype=float)
    for b in shown:
        rgba = matplotlib.colors.to_rgba(color(b))
        for (x, y, z) in cells_of(b):
            filled[x, y, z] = True
            colors[x, y, z] = rgba
    fig = plt.figure(figsize=(3.2, 3.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(filled, facecolors=colors, edgecolor=(0, 0, 0, 0.18), linewidth=0.3)
    ax.set_xlim(0, X)
    ax.set_ylim(0, Y)
    ax.set_zlim(0, Z)
    ax.set_box_aspect((X, Y, Z))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out, dpi=dpi, transparent=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bricks", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stages", type=int, default=5)
    ap.add_argument("--elev", type=float, default=20)
    ap.add_argument("--azim", type=float, default=-72)
    ap.add_argument("--ext", default="pdf")
    a = ap.parse_args()
    bricks = json.loads(a.bricks.read_text())
    bricks = grounded_subset(bricks)
    dim = 1 + max(max(b["anchor_x"] + b["size_x"], b["anchor_y"] + b["size_y"], b["anchor_z"] + 1)
                  for b in bricks)
    bbox = (dim, dim, dim)
    groups = build_stages(bricks, a.stages)
    a.out.mkdir(parents=True, exist_ok=True)
    cumulative = []
    for k, g in enumerate(groups, 1):
        cumulative += g
        render(cumulative, bbox, a.out / f"stage{k}.{a.ext}", a.elev, a.azim)
        print(f"stage {k}: +{len(g)} = {len(cumulative)}/{len(bricks)} bricks "
              f"(layers {sorted({b['anchor_z'] for b in g})})", flush=True)
    print(f"grounded bricks {len(bricks)}, {a.stages} stages, bbox {bbox}")


if __name__ == "__main__":
    main()
