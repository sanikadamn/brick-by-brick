"""Decode + audit-repair one DETR checkpoint over an entire validation split and
dump the repaired brick lists as JSON, so the buildability audit (connectivity +
HiGHS stability) can run off the GPU box. Mirrors compare_validation's DETR path.

    python scripts/dump_detr_bricks.py --data prepared --checkpoint ckpts/detr_best.pt \
        --out runs/detr_bricks/baseline.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brickbybrick.common.brick_audit import voxel_grid  # noqa: E402
from brickbybrick.viz.compare_validation import predict_batch  # noqa: E402
from brickbybrick.detr.runtime import load_checkpoint as load_detr  # noqa: E402
from brickbybrick.common.shrink_bricks import shrink_bricks  # noqa: E402
from brickbybrick.common.training_utils import resolve_device  # noqa: E402


def repair(bricks):
    rep, _ = shrink_bricks(bricks, priority="votes", anchor_mode="contained", on_unfit="drop")
    return [dict(size_x=int(b["size_x"]), size_y=int(b["size_y"]), size_z=1,
                 anchor_x=int(b["anchor_x"]), anchor_y=int(b["anchor_y"]),
                 anchor_z=int(b["anchor_z"]), type_id=int(b.get("type_id", -1)))
            for b in rep]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.5)
    a = p.parse_args()

    rows = [json.loads(l) for l in (a.data / f"{a.split}.jsonl").read_text().splitlines() if l.strip()]
    device = resolve_device("auto", "fp32")
    torch.set_num_threads(2)
    model = load_detr(a.checkpoint, device)[1]

    items = []
    for start in range(0, len(rows), a.batch_size):
        chunk = rows[start:start + a.batch_size]
        grids = []
        for row in chunk:
            with np.load(a.data / row["file"], allow_pickle=False) as d:
                grids.append(voxel_grid(d["input"]))
        tensor = torch.from_numpy(np.stack(grids)[:, None]).float().to(device)
        decoded = predict_batch(model, "DETR", tensor, a.threshold, 1)
        for row, bricks in zip(chunk, decoded):
            items.append(dict(structure_id=row.get("structure_id"),
                              category_id=row.get("category_id"),
                              bricks=repair(bricks)))
        if (start // a.batch_size) % 20 == 0 or start + a.batch_size >= len(rows):
            print(f"{min(start + a.batch_size, len(rows))}/{len(rows)}", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(checkpoint=str(a.checkpoint), split=a.split,
                                     structures=len(items), items=items)))
    print(f"wrote {a.out} ({len(items)} structures)", flush=True)


if __name__ == "__main__":
    main()
