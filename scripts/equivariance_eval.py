"""Rotational-equivariance and rotation-robustness evaluation for the learned
brick models.

Every brick spans one layer, so the voxel->brick task should be equivariant to
90-degree rotations about the vertical axis (the cyclic group C4; with flips,
the dihedral group D4). For a perfectly equivariant model, rotating the input
grid and then un-rotating the prediction returns the prediction on the original
grid, and any orientation-free metric is identical across the four orientations.

For each structure and each group element g we:
  1. transform the input occupancy grid by g,
  2. run the model, rasterize its bricks to a size-class voxel grid,
  3. un-transform that grid back to the canonical frame,
and compare to the canonical (identity) prediction. We report:
  * equivariance error  = voxel disagreement on brick size-class after aligning,
  * occupancy self-IoU  = how well the occupied set matches after aligning,
  * robustness (std over orientations) of gaps / IoU / overlap / composition,
scored in each rotated frame against the rotated reference so a truly
equivariant model has zero spread.

    /opt/pytorch/bin/python scripts/equivariance_eval.py --data prepared \
        --split val --models unet joint85 detr --group c4 --out runs/equiv_val
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brickbybrick.common.brick_audit import voxel_grid
from brickbybrick.core import FOOTPRINTS
from brickbybrick.detr.runtime import load_checkpoint as load_detr
from brickbybrick.joint.model import JointBrickUNet
from brickbybrick.common.backbone import BrickUNet
from brickbybrick.common.training_utils import resolve_device
from brickbybrick.viz.compare_validation import load_dense, predict_batch

SIZE_CLASSES = [(1, 1), (1, 2), (1, 4), (1, 6), (1, 8), (2, 2), (2, 4), (2, 6)]
SC_ID = {}
for _i, (_a, _b) in enumerate(SIZE_CLASSES):
    SC_ID[(_a, _b)] = _i + 1
    SC_ID[(_b, _a)] = _i + 1
SC_LABEL = [f"{a}x{b}" for a, b in SIZE_CLASSES]


def rasterize(bricks, dim):
    """Return (size-class label grid, coverage-count grid), indexed [Z,Y,X] to
    match voxel_grid / the reference occupancy."""
    label = np.zeros((dim, dim, dim), np.int16)
    count = np.zeros((dim, dim, dim), np.int16)
    for b in bricks:
        sc = SC_ID.get((int(b["size_x"]), int(b["size_y"])), 0)
        x, y, z = int(b["anchor_x"]), int(b["anchor_y"]), int(b["anchor_z"])
        if not (0 <= z < dim):
            continue
        for dx in range(int(b["size_x"])):
            for dy in range(int(b["size_y"])):
                xx, yy = x + dx, y + dy
                if 0 <= xx < dim and 0 <= yy < dim:
                    count[z, yy, xx] += 1
                    if sc:
                        label[z, yy, xx] = sc
    return label, count


def comp_hist(bricks):
    h = np.zeros(len(SIZE_CLASSES))
    for b in bricks:
        sc = SC_ID.get((int(b["size_x"]), int(b["size_y"])), 0)
        if sc:
            h[sc - 1] += 1
    return 100 * h / h.sum() if h.sum() else h


def rot_xy(arr, k):
    """Rotate a [Z,Y,X] grid k*90deg in the horizontal Y-X plane (about vertical Z)."""
    return np.rot90(arr, k, axes=(1, 2)).copy()


def group_elements(name):
    # each element = (num 90deg rotations k, flip-first bool)
    if name == "d4":
        return [(k, f) for f in (False, True) for k in range(4)]
    return [(k, False) for k in range(4)]


def apply_g(arr, k, flip):
    out = arr[:, :, ::-1].copy() if flip else arr    # reflect along X (last axis)
    return rot_xy(out, k)


def invert_g(arr, k, flip):
    out = rot_xy(arr, -k)
    return out[:, :, ::-1].copy() if flip else out


def load_models(a, device):
    models = {}
    if "unet" in a.models:
        models["Independent U-Net"] = ("dense", load_dense(a.unet, BrickUNet, None, device))
    if "joint85" in a.models:
        models["Joint85"] = ("dense", load_dense(a.joint85, JointBrickUNet, "joint85_v1", device))
    if "attention" in a.models and a.attention and Path(a.attention).exists():
        try:
            models["Joint85+attention"] = ("dense", load_dense(a.attention, JointBrickUNet, "joint85_v1", device))
        except Exception as e:                        # noqa: BLE001
            print(f"[warn] attention model skipped: {e}", flush=True)
    if "detr" in a.models:
        models["DETR"] = ("detr", load_detr(a.detr, device)[1])
    return models


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    p.add_argument("--models", nargs="+", default=["unet", "joint85", "attention", "detr"])
    p.add_argument("--unet", type=Path, default=Path("ckpts/unet_best.pt"))
    p.add_argument("--joint85", type=Path, default=Path("ckpts/joint85_best.pt"))
    p.add_argument("--attention", type=Path, default=Path("ckpts/attention_best.pt"))
    p.add_argument("--detr", type=Path, default=Path("ckpts/detr_best.pt"))
    p.add_argument("--group", default="c4", choices=["c4", "d4"])
    p.add_argument("--limit", type=int, default=0, help="cap structures (0=all)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-votes", type=int, default=1)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    device = resolve_device(a.device, "fp32")
    torch.set_num_threads(2)
    rows = [json.loads(l) for l in (a.data / f"{a.split}.jsonl").read_text().splitlines() if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    dim = 20
    elems = group_elements(a.group)
    models = load_models(a, device)
    print(f"{len(rows)} {a.split} structures, group {a.group} ({len(elems)} elements), "
          f"models {list(models)}, device {device}", flush=True)

    # accumulators per model
    acc = {m: dict(equiv_err=[], self_iou=[],
                   gaps=[], iou=[], overlap=[], nbricks=[], comp=[]) for m in models}

    def load_inputs(batch_rows):
        inp, ref = [], []
        for row in batch_rows:
            with np.load(a.data / row["file"], allow_pickle=False) as d:
                inp.append(voxel_grid(d["input"])[:dim, :dim, :dim])
                ref.append(voxel_grid(d["occupancy"])[:dim, :dim, :dim].astype(bool))
        return inp, ref

    done = 0
    for start in range(0, len(rows), a.batch_size):
        br = rows[start:start + a.batch_size]
        inputs, refs = load_inputs(br)
        # predictions per (model, element): bricks list per structure
        preds = {m: {} for m in models}
        for gi, (k, flip) in enumerate(elems):
            gi_inputs = np.stack([apply_g(g, k, flip) for g in inputs])[:, None]
            tens = torch.from_numpy(gi_inputs).float().to(device)
            for m, (kind, model) in models.items():
                preds[m][gi] = predict_batch(model, "DETR" if kind == "detr" else m,
                                              tens, a.threshold, a.min_votes)
        # per-structure metrics
        for si in range(len(br)):
            ref0 = refs[si]
            for m in models:
                labels_aligned, per_elem = [], dict(gaps=[], iou=[], overlap=[], nbricks=[], comp=[])
                for gi, (k, flip) in enumerate(elems):
                    bricks = preds[m][gi][si]
                    lab, cnt = rasterize(bricks, dim)
                    occ = lab > 0
                    ref_g = apply_g(ref0, k, flip)            # reference in this frame
                    gaps = int((ref_g & ~occ).sum())
                    inter = int((ref_g & occ).sum())
                    union = int((ref_g | occ).sum())
                    per_elem["gaps"].append(gaps)
                    per_elem["iou"].append(inter / max(1, union))
                    per_elem["overlap"].append(int((cnt > 1).sum()))
                    per_elem["nbricks"].append(len(bricks))
                    per_elem["comp"].append(comp_hist(bricks))
                    labels_aligned.append(invert_g(lab, k, flip))
                base = labels_aligned[0]
                errs, ious = [], []
                for lab_al in labels_aligned[1:]:
                    um = (base > 0) | (lab_al > 0)
                    disagree = (base != lab_al) & um
                    errs.append(disagree.sum() / max(1, um.sum()))
                    inter = ((base > 0) & (lab_al > 0)).sum()
                    union = um.sum()
                    ious.append(inter / max(1, union))
                acc[m]["equiv_err"].append(float(np.mean(errs)) if errs else 0.0)
                acc[m]["self_iou"].append(float(np.mean(ious)) if ious else 1.0)
                for key in ("gaps", "iou", "overlap", "nbricks"):
                    acc[m][key].append(np.std(per_elem[key]))     # spread across orientations
                comp_arr = np.stack(per_elem["comp"])
                acc[m]["comp"].append(float(np.mean(np.std(comp_arr, axis=0))))
        done += len(br)
        if start // (a.batch_size * 20) != (start - a.batch_size) // (a.batch_size * 20) or done == len(rows):
            print(f"  {done}/{len(rows)}", flush=True)

    summary = dict(split=a.split, group=a.group, structures=len(rows), models={})
    for m in models:
        d = acc[m]
        summary["models"][m] = dict(
            equivariance_error_pct=round(100 * float(np.mean(d["equiv_err"])), 3),
            occupancy_self_iou=round(float(np.mean(d["self_iou"])), 4),
            gaps_std_over_orient=round(float(np.mean(d["gaps"])), 3),
            iou_std_over_orient=round(float(np.mean(d["iou"])), 4),
            overlap_std_over_orient=round(float(np.mean(d["overlap"])), 3),
            nbricks_std_over_orient=round(float(np.mean(d["nbricks"])), 3),
            composition_std_pp=round(float(np.mean(d["comp"])), 3),
        )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "equivariance.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"saved {a.out/'equivariance.json'}", flush=True)


if __name__ == "__main__":
    main()
