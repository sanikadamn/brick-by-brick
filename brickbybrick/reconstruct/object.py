"""Reconstruct a centered object from upright photos and voxelize it for brick inference."""
import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from brickbybrick.core import GRID

# Approximate exterior brick body dimensions (stud excluded), in XYZ order.
BRICK_MM = np.array([7.8, 7.8, 9.6])


def central_component(mask):
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("No foreground found. Supply a foreground mask for this view.")
    ids = np.arange(1, count + 1)
    centers = np.asarray(ndimage.center_of_mass(mask, labels, ids))
    offset = (centers + 0.5) / mask.shape - 0.5
    area = np.bincount(labels.ravel())[1:]
    chosen = ids[np.argmax(area * np.exp(-12 * (offset**2).sum(axis=1)))]
    return labels == chosen


def load_views(paths, mask_dir):
    import torch

    views, masks = [], []
    session = None
    for path in paths:
        with Image.open(path) as source:
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
        alpha = rgba.getchannel("A")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=alpha)
        if mask_dir:
            with Image.open(mask_dir / (path.stem + ".png")) as image:
                mask = image.convert("L")
            if mask.size != rgb.size:
                raise ValueError(f"Mask must match upright photo dimensions for {path.name}")
        elif alpha.getextrema()[0] < 255:
            mask = alpha
        else:
            from rembg import new_session, remove
            if session is None:
                session = new_session("u2netp", providers=["CPUExecutionProvider"])
            mask = remove(rgb, session=session, only_mask=True)

        # Apply identical resize and padding to the original RGB and its silhouette.
        size = tuple(max(1, round(s * 518 / max(rgb.size))) for s in rgb.size)
        corner = tuple((518 - s) // 2 for s in size)
        canvas = Image.new("RGB", (518, 518), "white")
        canvas.paste(rgb.resize(size, Image.Resampling.LANCZOS), corner)
        matte = Image.new("L", canvas.size)
        matte.paste(mask.resize(size, Image.Resampling.NEAREST), corner)
        masks.append(central_component(np.asarray(matte) > 127))
        views.append(torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float() / 255)
    return torch.stack(views), np.stack(masks)


def predict(views, checkpoint, device):
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS is unavailable; use --device cpu or cuda.')
    model = VGGT.from_pretrained(checkpoint).to(device).eval()
    images = views[None].to(device)
    precision = nullcontext()
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        precision = torch.autocast("cuda", dtype=dtype)
    with torch.inference_mode():
        with precision:
            tokens, index = model.aggregator(images)
        # VGGT runs its camera and depth heads in FP32.
        poses = model.camera_head(tokens)[-1]
        depth, confidence = model.depth_head(tokens, images, index)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(poses, images.shape[-2:])
    return tuple(a[0].float().cpu().numpy() for a in
                 (depth[..., 0], confidence, extrinsic, intrinsic))


def reconstruct(depths, confidences, extrinsics, intrinsics, masks, resolution):
    """Carve a solid with silhouettes and free space in front of measured surfaces."""
    import trimesh
    from skimage.measure import marching_cubes

    clouds, reliable = [], []
    for depth, conf, pose, k, mask in zip(depths, confidences, extrinsics, intrinsics, masks):
        good = mask & np.isfinite(depth) & (depth > 0) & np.isfinite(conf)
        if good.sum() < 16:
            raise ValueError("Insufficient valid foreground depth in a view.")
        good &= conf >= np.percentile(conf[good], 20)
        reliable.append(good)
        y, x = np.nonzero(good)
        pixels = np.column_stack((x, y, np.ones_like(x)))
        camera = (pixels @ np.linalg.inv(k).T) * depth[y, x, None]
        clouds.append((camera - pose[:, 3]) @ pose[:, :3])
    low, high = np.percentile(np.concatenate(clouds), [0.5, 99.5], axis=0)
    step = (high - low).max() / resolution
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Degenerate camera reconstruction.")
    origin = low - 4 * step
    shape = np.ceil((high-low)/step).astype(int) + 9
    points = np.indices(shape, dtype=np.float32).reshape(3, -1).T * step + origin
    support = np.zeros(len(points), dtype=int)
    observed = np.zeros_like(support)
    for depth, good, pose, k, mask in zip(depths, reliable, extrinsics, intrinsics, masks):
        camera = points @ pose[:, :3].T + pose[:, 3]
        projected = camera @ k.T
        pixels = np.rint(projected[:, :2] / np.maximum(projected[:, 2:], 1e-8))
        x, y = pixels.T
        seen = (camera[:, 2] > 0) & (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
        x, y = pixels[seen].astype(int).T
        observed[seen] += 1
        silhouette = ndimage.binary_dilation(mask, iterations=2)
        support[seen] += silhouette[y, x] & (~good[y, x] | (camera[seen, 2] >= depth[y, x] - 2*step))
    solid = ((observed >= 2) & (support >= np.ceil(.8 * observed))).reshape(shape)
    labels, count = ndimage.label(solid)
    if not count:
        raise ValueError("Views disagree on object location. Check masks and view overlap.")
    solid = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
    field = ndimage.gaussian_filter(np.pad(solid, 1).astype(np.float32), sigma=.8)
    if field.max() <= .5:
        raise ValueError("Insufficient volume to mesh. Check masks and camera coverage.")
    vertices, faces, _, _ = marching_cubes(field, level=.5)
    mesh = trimesh.Trimesh(vertices=(vertices-1)*step + origin, faces=faces)
    mesh.fix_normals()
    # Upright photos: average camera-up establishes Z; first view establishes heading.
    up = -extrinsics[:, 1, :3].mean(axis=0)
    if np.linalg.norm(up) < .1:
        raise ValueError("Ambiguous up direction. Use consistently upright photos.")
    up /= np.linalg.norm(up)
    right = extrinsics[0, 0, :3].copy()
    right -= up * (up @ right)
    if np.linalg.norm(right) < .1:
        raise ValueError("First view has ambiguous heading. Choose an upright first view.")
    right /= np.linalg.norm(right)
    mesh.vertices = mesh.vertices @ np.stack([right, np.cross(up, right), up]).T
    return mesh


def fit_and_voxelize(mesh):
    """Scale uniformly into brick-body units. Output mesh and grid share an origin."""
    if not mesh.is_watertight or np.any(mesh.extents <= 0):
        raise ValueError("Solid voxelization requires a closed, nondegenerate mesh.")
    mesh = mesh.copy()
    mesh.apply_translation(-mesh.bounds[0])
    mesh.apply_scale(float(np.min(GRID * BRICK_MM / mesh.extents)))
    margin = (GRID * BRICK_MM - mesh.extents) / 2
    margin[2] = 0
    mesh.apply_translation(margin)
    z, y, x = np.indices((GRID, GRID, GRID))
    centers = (np.stack([x, y, z], axis=-1).reshape(-1, 3) + .5) * BRICK_MM
    inside = np.concatenate([mesh.contains(block) for block in np.array_split(centers, 32)])
    if not inside.any():
        raise ValueError("Mesh misses all grid-cell centers at model resolution.")
    return mesh, inside.reshape(1, GRID, GRID, GRID).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True, help="Directory of object photos")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--masks", type=Path, help="Optional upright foreground PNGs named by photo stem")
    p.add_argument("--checkpoint", default="facebook/VGGT-1B")
    p.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    p.add_argument("--save-geometry", type=Path, help="Save raw VGGT predictions before meshing for inspection/reuse")
    p.add_argument("--resolution", type=int, default=96, help="Fine reconstruction cells across longest extent")
    args = p.parse_args()
    paths = sorted(f for f in args.images.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if len(paths) < 2 or not 32 <= args.resolution <= 192:
        p.error("Supply at least two photos and a reconstruction resolution from 32 to 192.")
    if args.out.exists():
        p.error("Choose a new output directory.")
    if args.save_geometry and args.save_geometry.exists():
        p.error('--save-geometry must be a new file.')
    views, masks = load_views(paths, args.masks)
    print(f'Running VGGT on {len(paths)} views on {args.device}', flush=True)
    started = time.perf_counter()
    geometry = predict(views, args.checkpoint, args.device)
    inference_seconds = time.perf_counter() - started
    if args.save_geometry:
        args.save_geometry.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_geometry, depth=geometry[0], confidence=geometry[1],
                            extrinsics=geometry[2], intrinsics=geometry[3], masks=masks,
                            image_paths=np.array([str(path) for path in paths]))
    print('VGGT finished; reconstructing and voxelizing mesh', flush=True)
    started = time.perf_counter()
    mesh, occupancy = fit_and_voxelize(reconstruct(*geometry, masks, args.resolution))
    meshing_seconds = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "object"
        stage.mkdir()
        mesh.export(stage / "object.ply")
        np.savez_compressed(stage / "voxels.npz", input=occupancy, voxel_size_mm_xyz=BRICK_MM,
                            origin_mm_xyz=np.zeros(3))
        (stage / 'reconstruction.json').write_text(json.dumps(dict(
            images=[str(path.resolve()) for path in paths], checkpoint=args.checkpoint,
            device=args.device, resolution=args.resolution, inference_seconds=inference_seconds,
            meshing_seconds=meshing_seconds, occupied_cells=int(occupancy.sum()),
            mesh_watertight=bool(mesh.is_watertight),
            method='VGGT depth/cameras, silhouette and free-space carving, marching cubes'), indent=2))
        stage.rename(args.out)
    print(f"{len(paths)} views, {len(mesh.faces)} triangles, {occupancy.sum()} occupied cells in {args.out}")


if __name__ == "__main__":
    main()
