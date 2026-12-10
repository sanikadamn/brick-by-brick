"""Shape IoU, gaps, overlap and brick-size composition before and after overlap repair.

For one learned model, every structure of a prepared split is decoded exactly as in
``brickbybrick.viz.compare_validation`` (same vote decode, same ``shrink_bricks`` repair) and
scored against the required occupancy:

  * gaps      required voxels no brick covers (summed over structures),
  * IoU       |covered & required| / |covered | required| per structure, then averaged,
  * overlap   raw bricks that share a cell with another brick (mean per structure),
  * bricks    mean brick count,
  * comp err  mean absolute deviation, over the eight physical sizes, between the mean
              per-structure size shares and those of the reference layouts (points).

    python scripts/repair_iou_eval.py --kind joint85 --name Joint85 \
        --checkpoint ckpts/joint85_best.pt --data data/prepared --out runs/repair_iou/joint85
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brickbybrick.common.backbone import BrickUNet  # noqa: E402
from brickbybrick.common.shrink_bricks import shrink_bricks  # noqa: E402
from brickbybrick.common.training_utils import resolve_device  # noqa: E402
from brickbybrick.core import FOOTPRINTS  # noqa: E402
from brickbybrick.detr.runtime import load_checkpoint as load_detr  # noqa: E402
from brickbybrick.joint.model import JointBrickUNet  # noqa: E402
from brickbybrick.viz.compare_validation import load_dense, predict_batch, validation_batches  # noqa: E402

SIZES = [(1, 1), (1, 2), (1, 4), (1, 6), (1, 8), (2, 2), (2, 4), (2, 6)]
SIZE_ID = {**{s: i for i, s in enumerate(SIZES)}, **{(b, a): i for i, (a, b) in enumerate(SIZES)}}
DIM = 20


def brick_cells(brick):
    """Grid cells [z, y, x] of one brick that fall inside the 20-cube."""
    z = int(brick["anchor_z"])
    if not 0 <= z < DIM:
        return []
    x0, y0 = int(brick["anchor_x"]), int(brick["anchor_y"])
    return [(z, y0 + dy, x0 + dx) for dx in range(int(brick["size_x"])) for dy in range(int(brick["size_y"]))
            if 0 <= x0 + dx < DIM and 0 <= y0 + dy < DIM]


def score(bricks, required):
    count = np.zeros((DIM, DIM, DIM), np.int16)
    cells = [brick_cells(b) for b in bricks]
    for cs in cells:
        for c in cs:
            count[c] += 1
    covered = count > 0
    union = int((covered | required).sum())
    shares = np.zeros(len(SIZES))
    for b in bricks:
        shares[SIZE_ID[(int(b["size_x"]), int(b["size_y"]))]] += 1
    return dict(
        gaps=int((required & ~covered).sum()),
        extra=int((covered & ~required).sum()),
        iou=int((covered & required).sum()) / union if union else 1.0,
        overlap=sum(any(count[c] > 1 for c in cs) for cs in cells),
        bricks=len(bricks),
        shares=100 * shares / shares.sum() if shares.sum() else shares,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["unet", "joint85", "detr"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--limit", type=int, default=0, help="cap structures (0 = all)")
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("K", "N"),
                   help="score only structures K, K+N, K+2N, ... (parallel runs; merge per_structure.npz)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-votes", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    device = resolve_device(a.device, "fp32")
    if a.kind == "detr":
        model = load_detr(a.checkpoint, device)[1]
    else:
        cls, representation = (BrickUNet, None) if a.kind == "unet" else (JointBrickUNet, "joint85_v1")
        model = load_dense(a.checkpoint, cls, representation, device)
    rows = [json.loads(line) for line in (a.data / f"{a.split}.jsonl").read_text().splitlines() if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    rows = rows[a.shard[0]::a.shard[1]]

    stages = ("before", "after")
    per = {s: dict(gaps=[], extra=[], iou=[], overlap=[], bricks=[], shares=[]) for s in stages}
    reference_shares = []
    done = 0
    for inputs, references, targets in validation_batches(a.data, rows, a.batch_size):
        decoded = predict_batch(model, "DETR" if a.kind == "detr" else a.name, inputs.to(device),
                                a.threshold, a.min_votes)
        for bricks, reference, (_, type_ids, _) in zip(decoded, references, targets):
            required = np.asarray(reference).astype(bool)
            repaired, _ = shrink_bricks(bricks, priority="votes", anchor_mode="contained", on_unfit="drop")
            for stage, assembly in zip(stages, (bricks, repaired)):
                for key, value in score(assembly, required).items():
                    per[stage][key].append(value)
            ref = np.zeros(len(SIZES))
            for t in type_ids:
                ref[SIZE_ID[tuple(FOOTPRINTS[int(t)])]] += 1
            reference_shares.append(100 * ref / ref.sum() if ref.sum() else ref)
        done += len(references)
        if done % 320 == 0 or done == len(rows):
            print(f"{a.name}: {done}/{len(rows)}", flush=True)

    reference_mean = np.mean(reference_shares, axis=0)
    summary = dict(name=a.name, kind=a.kind, checkpoint=str(a.checkpoint), split=a.split, structures=len(rows),
                   reference_size_shares=dict(zip([f"{x}x{y}" for x, y in SIZES], reference_mean.round(3).tolist())))
    for stage in stages:
        d = per[stage]
        iou = np.array(d["iou"])
        mean_shares = np.mean(d["shares"], axis=0)
        summary[stage] = dict(
            gaps_total=int(np.sum(d["gaps"])),
            extra_voxels_total=int(np.sum(d["extra"])),
            iou_mean=float(iou.mean()),
            iou_min=float(iou.min()),
            iou_exact_pct=float(100 * (iou == 1).mean()),
            overlapping_bricks_mean=float(np.mean(d["overlap"])),
            bricks_mean=float(np.mean(d["bricks"])),
            composition_error_pp=float(np.abs(mean_shares - reference_mean).mean()),
            size_shares=dict(zip([f"{x}x{y}" for x, y in SIZES], mean_shares.round(3).tolist())),
        )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(a.out / "per_structure.npz",
                        **{f"{s}_{k}": np.array(per[s][k]) for s in stages for k in ("gaps", "extra", "iou", "overlap", "bricks")})
    b, r = summary["before"], summary["after"]
    print(f"{a.name}: gaps {b['gaps_total']} -> {r['gaps_total']} | IoU {b['iou_mean']:.4f} -> {r['iou_mean']:.4f} | "
          f"overlap {b['overlapping_bricks_mean']:.1f} | bricks {b['bricks_mean']:.1f} -> {r['bricks_mean']:.1f} | "
          f"comp err {b['composition_error_pp']:.2f} -> {r['composition_error_pp']:.2f}", flush=True)


if __name__ == "__main__":
    main()
