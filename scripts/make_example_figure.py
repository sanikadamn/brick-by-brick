"""Compose a 4-object x 5-column comparison grid from examples.json: ground truth
next to each overnight model's reconstruction, rendered as size-colored voxels.

    python scripts/make_example_figure.py --examples artifacts/overnight_results/examples.json \
        --out artifacts/overnight_results/example_reconstructions
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brickbybrick.reconstruct.render import SIZE_COLORS  # noqa: E402

COLUMNS = ["Ground truth", "Independent U-Net", "Joint85", "DETR", "DETR+aug"]
SIZE_ORDER = [(1, 1), (1, 2), (1, 4), (1, 6), (1, 8), (2, 2), (2, 4), (2, 6)]
OBJ_NAME = {"04379243": "Table", "04256520": "Sofa", "03001627": "Chair",
            "02871439": "Bookshelf", "02691156": "Airplane"}
ELEV, AZIM = 22, -58


def to_voxels(bricks, dims):
    X, Y, Z = dims
    filled = np.zeros((X, Y, Z), bool)
    colors = np.zeros((X, Y, Z, 4))
    for b in bricks:
        c = mcolors.to_rgba(SIZE_COLORS[tuple(sorted((b["size_x"], b["size_y"])))])
        for xx in range(b["anchor_x"], b["anchor_x"] + b["size_x"]):
            for yy in range(b["anchor_y"], b["anchor_y"] + b["size_y"]):
                zz = b["anchor_z"]
                if 0 <= xx < X and 0 <= yy < Y and 0 <= zz < Z:
                    filled[xx, yy, zz] = True
                    colors[xx, yy, zz] = c
    return filled, colors


def bounds(bricks_lists):
    X = Y = Z = 1
    for bricks in bricks_lists:
        for b in bricks:
            X = max(X, b["anchor_x"] + b["size_x"])
            Y = max(Y, b["anchor_y"] + b["size_y"])
            Z = max(Z, b["anchor_z"] + 1)
    return X, Y, Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    data = json.loads(a.examples.read_text())
    examples = data["examples"]
    nr, nc = len(examples), len(COLUMNS)

    fig = plt.figure(figsize=(2.55 * nc, 2.75 * nr), facecolor="white")
    for r, ex in enumerate(examples):
        dims = bounds([ex["bricks"][c] for c in COLUMNS])
        span = max(dims)
        for c, col in enumerate(COLUMNS):
            ax = fig.add_subplot(nr, nc, r * nc + c + 1, projection="3d")
            filled, colors = to_voxels(ex["bricks"][col], dims)
            ax.voxels(filled, facecolors=colors, edgecolor=(0, 0, 0, 0.14), linewidth=0.15)
            ax.set_xlim(0, span); ax.set_ylim(0, span); ax.set_zlim(0, span)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=ELEV, azim=AZIM)
            ax.set_axis_off()
            n = ex["counts"][col]
            if r == 0:
                ax.set_title(col, fontsize=12, fontweight="bold", pad=-2, color="#15314f")
            ax.text2D(0.5, 0.02, f"{n} bricks", transform=ax.transAxes,
                      ha="center", va="bottom", fontsize=8.5, color="#5d6f80")
        name = OBJ_NAME.get(ex.get("category_id"), "Object")
        fig.text(0.008, 1 - (r + 0.5) / nr, f"{name}\n(GT {ex['counts']['Ground truth']})",
                 ha="left", va="center", fontsize=11, fontweight="bold",
                 rotation=90, color="#15314f")

    handles = [Patch(facecolor=SIZE_COLORS[s], edgecolor="none",
                     label=f"{s[0]}×{s[1]}") for s in SIZE_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=len(SIZE_ORDER),
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.004),
               title="Brick footprint (studs)", title_fontsize=9.5)
    fig.suptitle("Per-object reconstructions across the overnight models",
                 fontsize=14, fontweight="bold", color="#15314f", y=0.995)
    fig.subplots_adjust(left=0.045, right=0.998, top=0.94, bottom=0.055,
                        wspace=0.02, hspace=0.04)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=180)
    print(f"wrote {a.out}.png / .pdf")


if __name__ == "__main__":
    main()
