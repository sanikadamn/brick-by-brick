"""Run every overnight model on a handful of validation structures and dump the
decoded (audit-repaired) brick lists as JSON, so a figure can be rendered off the
GPU box. Reuses the exact inference path from compare_validation.py.

    python scripts/dump_example_predictions.py --data prepared \
        --unet ckpts/unet_best.pt --joint85 ckpts/joint85_best.pt \
        --detr ckpts/detr_best.pt --detr-aug runs/detr_aug_ft/best.pt \
        --out runs/example_preds/examples.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brickbybrick.common.brick_audit import voxel_grid
from brickbybrick.viz.compare_validation import load_dense, predict_batch
from brickbybrick.detr.runtime import load_checkpoint as load_detr
from brickbybrick.joint.model import JointBrickUNet
from brickbybrick.common.backbone import BrickUNet
from brickbybrick.common.shrink_bricks import shrink_bricks
from brickbybrick.common.training_utils import resolve_device


def truth_bricks(raw):
    """raw[:, :5] = size_x, size_y, x, y, z  ->  render-ready brick dicts."""
    out = []
    for i, row in enumerate(np.asarray(raw)):
        sx, sy, x, y, z = (int(v) for v in row[:5])
        out.append(dict(id=i, type_id=-1, size_x=sx, size_y=sy, size_z=1,
                        anchor_x=x, anchor_y=y, anchor_z=z))
    return out


def clean(bricks):
    """Audit-repair into an overlap-free list that render_bricks can draw."""
    repaired, _ = shrink_bricks(bricks, priority="votes",
                                anchor_mode="contained", on_unfit="drop")
    return [dict(id=i, type_id=int(b.get("type_id", -1)),
                 size_x=int(b["size_x"]), size_y=int(b["size_y"]), size_z=1,
                 anchor_x=int(b["anchor_x"]), anchor_y=int(b["anchor_y"]),
                 anchor_z=int(b["anchor_z"])) for i, b in enumerate(repaired)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--unet", type=Path, required=True)
    p.add_argument("--joint85", type=Path, required=True)
    p.add_argument("--detr", type=Path, required=True)
    p.add_argument("--detr-aug", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--indices", type=str, default="",
                   help="comma-separated val-row indices; empty picks a spread by brick count")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-votes", type=int, default=1)
    a = p.parse_args()

    rows = [json.loads(l) for l in (a.data / "val.jsonl").read_text().splitlines() if l.strip()]
    if a.indices:
        picks = [int(i) for i in a.indices.split(",")]
    else:
        # four structures spanning small -> large, avoiding the extremes
        order = sorted(range(len(rows)), key=lambda i: rows[i].get("brick_count", 0))
        order = [i for i in order if 25 <= rows[i].get("brick_count", 0) <= 400]
        picks = [order[int(f * (len(order) - 1))] for f in (0.15, 0.40, 0.65, 0.88)]
    print("picked rows:", picks, "brick_counts:",
          [rows[i].get("brick_count") for i in picks], flush=True)

    device = resolve_device("auto", "fp32")
    torch.set_num_threads(2)
    models = {
        "Independent U-Net": ("dense", load_dense(a.unet, BrickUNet, None, device)),
        "Joint85": ("dense", load_dense(a.joint85, JointBrickUNet, "joint85_v1", device)),
        "DETR": ("detr", load_detr(a.detr, device)[1]),
        "DETR+aug": ("detr", load_detr(a.detr_aug, device)[1]),
    }

    examples = []
    for idx in picks:
        row = rows[idx]
        with np.load(a.data / row["file"], allow_pickle=False) as d:
            inp = voxel_grid(d["input"])
            gt = truth_bricks(d["bricks"])
        tensor = torch.from_numpy(inp[None, None]).float().to(device)
        preds = {"Ground truth": gt}
        for name, (kind, model) in models.items():
            decoded = predict_batch(model, "DETR" if kind == "detr" else name,
                                    tensor, a.threshold, a.min_votes)[0]
            preds[name] = clean(decoded)
        examples.append(dict(
            row=idx, structure_id=row.get("structure_id"),
            category_id=row.get("category_id"),
            caption=(row.get("captions") or [""])[0],
            brick_count=row.get("brick_count"),
            counts={k: len(v) for k, v in preds.items()},
            bricks=preds,
        ))
        print(f"row {idx}: " + ", ".join(f"{k}={len(v)}" for k, v in preds.items()), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(data=str(a.data), examples=examples), indent=1))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
