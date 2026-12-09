"""Animated build of the Stanford bunny: bricks rain down from above the frame
in the grounded build order derived by assembly_order.py, viewed from the front.
Many bricks are in flight at once, so successive layers blend together as they
fall. Brick faces are colored by size on a blue spectrum, and a matching legend
strip plus a progress bar are overlaid on every frame.

    python scripts/bunny_build_gif.py --bricks artifacts/bunny/bunny_packed.json \
        --out artifacts/bunny/bunny_build.gif
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib as mpl  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import imageio.v2 as imageio  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from assembly_order import cells_of, grounded_subset  # noqa: E402

INK = "#15314f"
MUTED = "#5d6f80"
BAR_BG = "#dbe3ec"
BAR_FG = "#2b7bd6"
# legend order matches the paper's size histogram
SIZE_ORDER = [(1, 1), (1, 2), (1, 4), (1, 6), (1, 8), (2, 2), (2, 4), (2, 6)]
SIZE_LABEL = {s: f"{s[0]}×{s[1]}" for s in SIZE_ORDER}

# blue spectrum: smallest brick light, largest brick dark
_BLUES = mpl.colormaps["Blues"]
BLUE_COLORS = {s: _BLUES(0.32 + 0.60 * i / (len(SIZE_ORDER) - 1))
               for i, s in enumerate(SIZE_ORDER)}


def size_rgba(b):
    return BLUE_COLORS[tuple(sorted((b["size_x"], b["size_y"])))]


def frame(bricks, dzs, visible, placed, total, dim, grid_z, view_z, elev, azim):
    """Render one frame. bricks[i] is drawn at its cells shifted up by dzs[i];
    only indices in `visible` are drawn."""
    fig = plt.figure(figsize=(4.8, 5.1), facecolor="white")
    ax = fig.add_axes([0.0, 0.11, 1.0, 0.82], projection="3d")

    filled = np.zeros((dim, dim, grid_z), bool)
    colors = np.zeros((dim, dim, grid_z, 4))
    for i in visible:
        rgba = size_rgba(bricks[i])
        dz = dzs[i]
        for (x, y, z) in cells_of(bricks[i]):
            zz = z + dz
            if 0 <= zz < grid_z:
                filled[x, y, zz] = True
                colors[x, y, zz] = rgba
    ax.voxels(filled, facecolors=colors, edgecolor=(0.08, 0.19, 0.31, 0.28),
              linewidth=0.22)

    ax.set_xlim(0, dim); ax.set_ylim(0, dim); ax.set_zlim(0, view_z)
    ax.set_box_aspect((dim, dim, view_z))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    ov = fig.add_axes([0.0, 0.0, 1.0, 1.0]); ov.set_axis_off()
    ov.set_xlim(0, 1); ov.set_ylim(0, 1)

    # progress bar
    x0, x1, yb, h = 0.16, 0.84, 0.095, 0.012
    frac = placed / total
    ov.add_patch(FancyBboxPatch((x0, yb), x1 - x0, h,
                 boxstyle="round,pad=0,rounding_size=0.006",
                 linewidth=0, facecolor=BAR_BG, zorder=2))
    if frac > 0:
        ov.add_patch(FancyBboxPatch((x0, yb), (x1 - x0) * frac, h,
                     boxstyle="round,pad=0,rounding_size=0.006",
                     linewidth=0, facecolor=BAR_FG, zorder=3))
    fig.text(0.86, 0.1, f"{placed}/{total}", ha="left", va="center",
             fontsize=7.5, color=MUTED)

    # legend strip (brick size -> blue shade)
    n = len(SIZE_ORDER)
    lx0, lx1, ly = 0.075, 0.925, 0.045
    step = (lx1 - lx0) / n
    sw = 0.022
    for i, s in enumerate(SIZE_ORDER):
        cx = lx0 + i * step
        ov.add_patch(FancyBboxPatch((cx, ly), sw, sw * 0.72,
                     boxstyle="round,pad=0,rounding_size=0.004",
                     linewidth=0, facecolor=BLUE_COLORS[s], zorder=3))
        fig.text(cx + sw + 0.006, ly + sw * 0.34, SIZE_LABEL[s],
                 ha="left", va="center", fontsize=6.6, color=INK)

    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bricks", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stagger", type=int, default=1,
                    help="frames between successive brick releases")
    ap.add_argument("--fall", type=int, default=14,
                    help="frames each brick takes to fall into place")
    ap.add_argument("--elev", type=float, default=12)
    ap.add_argument("--azim", type=float, default=-52)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--hold", type=float, default=0.4)
    a = ap.parse_args()

    raw = json.loads(a.bricks.read_text())
    bricks = grounded_subset(raw)
    order = sorted(bricks, key=lambda b: (b["anchor_z"], b["anchor_y"], b["anchor_x"]))
    total = len(order)
    dim = 1 + max(max(b["anchor_x"] + b["size_x"], b["anchor_y"] + b["size_y"], b["anchor_z"] + 1)
                  for b in bricks)
    view_z = max(b["anchor_z"] for b in bricks) + 2            # visible height
    ceiling = view_z + max(6, view_z // 2)                      # release above frame
    grid_z = ceiling + 2
    # each brick starts at the common ceiling and falls to its anchor_z
    dz_max = [ceiling - b["anchor_z"] for b in order]
    release = [i * a.stagger for i in range(total)]
    last = release[-1] + a.fall

    kw = dict(total=total, dim=dim, grid_z=grid_z, view_z=view_z,
              elev=a.elev, azim=a.azim)
    frames = []
    for t in range(last + 1):
        dzs, visible, placed = [0] * total, [], 0
        for i in range(total):
            e = t - release[i]
            if e < 0:
                continue
            visible.append(i)
            placed += 1
            p = min(1.0, e / a.fall)
            dzs[i] = int(round(dz_max[i] * (1.0 - p * p)))   # gravity ease-in
        frames.append(frame(order, dzs, visible, placed, **kw))
        if t % 40 == 0 or t == last:
            print(f"frame {t}/{last}  placed {placed}/{total}", flush=True)
    for _ in range(int(a.hold * a.fps)):
        frames.append(frames[-1])

    imageio.mimsave(a.out, frames, fps=a.fps, loop=0)
    print(f"wrote {a.out} ({len(frames)} frames @ {a.fps}fps, {a.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
