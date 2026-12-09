"""Run photo reconstruction, voxelization, brick inference, overlap repair and rendering."""
import argparse
from html import escape
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brickbybrick.reconstruct.object import BRICK_MM, fit_and_voxelize, load_views, predict, reconstruct

ROOT = Path(__file__).resolve().parent


def photo_previews(views, masks, paths, out):
    # One row per view keeps the model input and its foreground mask side by side.
    fig, axes = plt.subplots(len(paths), 2, figsize=(7, 3.3 * len(paths)), squeeze=False)
    for row, (image, mask, path) in enumerate(zip(views, masks, paths)):
        rgb = image.permute(1, 2, 0).numpy()
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(path.name)
        axes[row, 1].imshow(np.where(mask[..., None], rgb, 0.8))
        axes[row, 1].set_title("Selected foreground")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def depth_preview(depths, masks, out):
    fig, axes = plt.subplots(len(masks), 1, figsize=(4, 3.5 * len(masks)), squeeze=False)
    for index, (depth, mask) in enumerate(zip(depths, masks)):
        ax = axes[index, 0]
        visible = np.ma.masked_where(~mask | ~np.isfinite(depth) | (depth <= 0), depth)
        im = ax.imshow(visible, cmap="viridis")
        fig.colorbar(im, ax=ax, label="VGGT depth (relative units)")
        ax.set_title(f"View {index+1}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


#def geometry_previews(mesh, occupancy, out):
#    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
#
#    volume = occupancy[0].transpose(2, 1, 0).astype(bool)
#    edges = np.indices(tuple(np.array(volume.shape) + 1)) * BRICK_MM[:, None, None, None]
#    limits = np.array(volume.shape) * BRICK_MM
#    for name in ("mesh", "voxels"):
#        fig = plt.figure(figsize=(7, 6))
#        ax = fig.add_subplot(projection="3d")
#        if name == "mesh":
#            # Use all exported triangles; plot_trisurf can retriangulate over holes.
#            faces = Poly3DCollection(mesh.triangles, facecolors="#5696ac", shade=True,
#                                     linewidths=0, antialiased=False)
#            ax.add_collection3d(faces)
#        else:
#            # Give every occupied cell a visible boundary, like the brick-grid input.
#            ax.voxels(*edges, volume, facecolors="#70a9b8", edgecolor="#244653", linewidth=0.7)
#        ax.set(xlim=(0, limits[0]), ylim=(0, limits[1]), zlim=(0, limits[2]),
#               xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
#        ax.set_box_aspect(limits)
#        ax.view_init(elev=23, azim=-60)
#        if name == "voxels":
#            ax.set(xlim=(0, limits[0]), ylim=(0, limits[1]), zlim=(0, limits[2]))
#            ax.set_box_aspect((1, 1, 1))
#            ax.view_init(elev=25, azim=-55)
#        fig.savefig(out / f"{name}.png", dpi=140, bbox_inches="tight")
#        plt.close(fig)

def geometry_previews(mesh, occupancy, out):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    # occupancy[0] is (X, Y, Z); transpose to (Z, Y, X) for ax.voxels, matching the standalone script.
    raw_voxels = occupancy[0].astype(bool)
    voxels = np.transpose(raw_voxels, (2, 1, 0))
    nx, ny, nz = voxels.shape
    dx, dy, dz = np.asarray(BRICK_MM, dtype=float).flatten()

    # Physical coordinate grids for voxel corners (N + 1 along each axis)
    gx, gy, gz = np.meshgrid(
        np.arange(nx + 1) * dx,
        np.arange(ny + 1) * dy,
        np.arange(nz + 1) * dz,
        indexing="ij",
    )

    for name in ("mesh", "voxels"):
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")
        if name == "mesh":
            # Use all exported triangles; plot_trisurf can retriangulate over holes.
            faces = Poly3DCollection(
                mesh.triangles,
                facecolors="#5696ac",
                shade=True,
                linewidths=0,
                antialiased=False,
            )
            ax.add_collection3d(faces)
            ax.set_box_aspect((nx * dx, ny * dy, nz * dz))
            ax.view_init(elev=23, azim=-60)
        else:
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
            ax.set_box_aspect((nx * dx, ny * dy, nz * dz))
            # azim=-45 puts X on the lower-left axis and Y on the lower-right axis
            ax.view_init(elev=25, azim=-45)

        ax.set(
            xlim=(0, nx * dx),
            ylim=(0, ny * dy),
            zlim=(0, nz * dz),
            xlabel="X (mm)",
            ylabel="Y (mm)",
            zlabel="Z (mm)",
        )
        fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

def gallery(out, model_label):
    images = [
        ("Input photos and foreground masks", "photos.png"),
        ("Predicted depth per view", "depth.png"),
        ("Reconstructed mesh", "mesh.png"),
        ("Occupied brick-sized voxels", "voxels.png"),
        (f"Raw {model_label} brick prediction and overlaps", "raw/audit_slice.png"),
        ("Brick coverage before and after repair", "repaired/repair_slice.png"),
        ("Final brick assembly", "assembly.svg"),
    ]
    sections = [f'<section><h2>{escape(label)}</h2><a href="{path}"><img src="{path}" '
                f'alt="{escape(label)}"></a></section>' for label, path in images]
    (out / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Photo to brick assembly</title>'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<style>body{max-width:960px;margin:2rem auto;padding:0 1rem;font:16px system-ui}'
        'img{max-width:100%;height:auto}section{margin-bottom:3rem}</style>'
        '<h1>Photo to brick assembly</h1>' + '\n'.join(sections) + '</html>', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New run directory")
    parser.add_argument("--masks", type=Path, help="Optional foreground masks named by photo stem")
    parser.add_argument("--vggt-checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--brick-model", choices=("detr", "joint85", "unet"), default="joint85")
    parser.add_argument("--brick-checkpoint", "--checkpoint", type=Path,
                        help="Override the selected brick model's default inference checkpoint")
    parser.add_argument("--brick-python", default=sys.executable, help="Python with brick model dependencies")
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    args = parser.parse_args()
    paths = sorted(p for p in args.images.iterdir() if p.is_file() and
                   p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if len(paths) < 2:
        parser.error("Supply at least two overlapping photos.")
    if args.brick_model == "joint85":
        default_run = "joint85_c32_wd1e2"
        audit_script = "audit_checkpoint.py"
        audit_options = ["--require-joint85"]
        model_label = "Joint85"
    elif args.brick_model == "unet":
        default_run = "brick_unet_v1"
        audit_script = "audit_checkpoint.py"
        audit_options = []
        model_label = "BrickUNet"
    else:
        default_run = "detr_c32_d128_v1"
        audit_script = "audit_detr.py"
        audit_options = []
        model_label = "DETR"
    checkpoint = args.brick_checkpoint or ROOT / "brick_runs" / default_run / "best.pt"
    if not checkpoint.is_file():
        parser.error(f"Missing {model_label} checkpoint: {checkpoint}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    views, masks = load_views(paths, args.masks)
    photo_previews(views, masks, paths, out / "photos.png")
    geometry = predict(views, args.vggt_checkpoint, args.device)
    depth_preview(geometry[0], masks, out / "depth.png")
    surface = reconstruct(*geometry, masks, resolution=96)
    mesh, occupancy = fit_and_voxelize(surface)
    mesh.export(out / "object.ply")
    np.savez_compressed(out / "voxels.npz", input=occupancy, voxel_size_mm_xyz=BRICK_MM,
                        origin_mm_xyz=np.zeros(3))
    geometry_previews(mesh, occupancy, out)

    subprocess.run([args.brick_python, ROOT / audit_script, *audit_options, "--checkpoint", checkpoint,
                    "--input", out / "voxels.npz", "--out", out / "raw", "--device", "cpu" if args.device == "mps" else args.device],
                   check=True)
    subprocess.run([args.brick_python, ROOT / "shrink_bricks.py", "--audit-dir", out / "raw",
                    "--out", out / "repaired"], check=True)
    subprocess.run([sys.executable, ROOT / "render_bricks.py", out / "repaired/bricks.json",
                    "--out", out / "assembly.svg"], check=True)
    gallery(out, model_label)
    print(f"Open {out / 'index.html'}")


if __name__ == "__main__":
    main()
