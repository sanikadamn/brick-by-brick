import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Enables saving images without a display/GUI
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize a 3D voxel occupancy .npz file."
    )
    parser.add_argument(
        "npz_path",
        nargs="?",
        default="voxels.npz",
        type=Path,
        help="Path to the input voxels.npz file (default: voxels.npz)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output image path (default: <npz_stem>_view.png)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    npz_path: Path = args.npz_path

    if not npz_path.exists():
        raise FileNotFoundError(f"Input file not found: {npz_path}")

    output_path: Path = (
        args.output
        if args.output is not None
        else npz_path.with_name(f"{npz_path.stem}_view.png")
    )

    # 1. Load data
    with np.load(npz_path) as data:
        raw_voxels = data["input"].squeeze(0) > 0.5
        voxel_size = data["voxel_size_mm_xyz"].flatten()  # [dx, dy, dz] in mm

    # If axis 0 of raw_voxels is Z (e.g., shape (Z, Y, X)), reorder to (X, Y, Z).
    # If your data is already (X, Y, Z) and only rotated, set voxels = raw_voxels.
    voxels = np.transpose(raw_voxels, (2, 1, 0))
    nx, ny, nz = voxels.shape

    dx, dy, dz = voxel_size

    # 2. Build physical coordinate grids for voxel corners (N + 1 along each axis)
    gx, gy, gz = np.meshgrid(
        np.arange(nx + 1) * dx,
        np.arange(ny + 1) * dy,
        np.arange(nz + 1) * dz,
        indexing="ij",
    )

    # 3. Plot
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.voxels(
        gx,
        gy,
        gz,
        voxels,
        facecolors="cornflowerblue",
        edgecolor="k",
        linewidth=0.3,
        alpha=0.9,
    )

    # 4. Enforce true physical aspect ratio and labels
    ax.set_box_aspect((nx * dx, ny * dy, nz * dz))
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title(f"Voxel Occupancy View ({npz_path.name})")

    # azim=-45 puts X on the lower-left axis and Y on the lower-right axis
    ax.view_init(elev=25, azim=-45)

    # 5. Save to file and free memory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visualization to {output_path}")


if __name__ == "__main__":
    main()
