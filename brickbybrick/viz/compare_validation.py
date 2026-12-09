"""Compare three trained brick models on every structure in val.jsonl."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np
import torch

from brickbybrick.common.brick_audit import decode_votes, voxel_grid
from brickbybrick.core import FOOTPRINTS
from brickbybrick.detr.geometry import decode_queries, target_from_arrays
from brickbybrick.detr.runtime import SetMetrics, load_checkpoint as load_detr
from brickbybrick.joint.model import JointBrickUNet
from brickbybrick.common.backbone import BrickUNet
from brickbybrick.common.shrink_bricks import shrink_bricks
from brickbybrick.common.training_utils import resolve_device


RUNS = Path(__file__).resolve().parent / "brick_runs"
MODELS = ("Independent U-Net", "Joint85", "DETR")
TRUTH = "Validation data"
COLORS = dict(zip((*MODELS, TRUTH), ("#276799", "#bf5a18", "#16816c", "#454552")))
PART_NAMES = [f"{x}×{y}" for x, y in FOOTPRINTS]


def load_dense(path, cls, representation, device):
    with path.open("rb") as f:
        if f.read(80).startswith(b"version https://git-lfs.github.com"):
            raise ValueError(f"{path} is a Git LFS pointer. Supply the trained weights.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("representation") != representation:
        raise ValueError(f"{path} is incompatible with {cls.__name__}")
    model = cls(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def validation_batches(root, rows, batch_size):
    for start in range(0, len(rows), batch_size):
        inputs, references, targets = [], [], []
        for row in rows[start:start + batch_size]:
            path = root / row["file"]
            with np.load(path, allow_pickle=False) as data:
                inputs.append(voxel_grid(data["input"]))
                references.append(voxel_grid(data["occupancy"])[:20, :20, :20])
                # Validates brick instances against clean occupancy. Also handles
                # older archives containing only the dense type/anchor labels.
                targets.append(target_from_arrays(data))
        yield torch.from_numpy(np.stack(inputs)[:, None]).float(), references, targets


@torch.inference_mode()
def predict_batch(model, name, inputs, threshold, min_votes):
    if name == "DETR":
        outputs = model(inputs[:, :, :20, :20, :20].contiguous())
        types = outputs["type_logits"].float().cpu().numpy()
        anchors = outputs["anchor_logits"].float().cpu().numpy()
        return [decode_queries(t, a, threshold) for t, a in zip(types, anchors)]
    outputs = model(inputs)
    occupancy = outputs["occupancy"][:, 0].float().sigmoid().cpu().numpy()
    types = outputs["brick_type"].argmax(1).cpu().numpy()
    offsets = outputs["anchor_offset"].float().cpu().numpy()
    return [decode_votes(p, t, d, threshold, min_votes)[0]
            for p, t, d in zip(occupancy, types, offsets)]


class Composition:
    """Each structure has equal weight. Empty assemblies contribute all zeros."""

    def __init__(self):
        self.sums = np.zeros(len(FOOTPRINTS))
        self.samples = 0
        self.empty = 0

    def add(self, type_ids):
        self.samples += 1
        if len(type_ids):
            counts = np.bincount(type_ids, minlength=len(FOOTPRINTS))
            self.sums += 100 * counts / len(type_ids)
        else:
            self.empty += 1

    def result(self):
        return dict(empty_outputs=self.empty,
                    mean_percent_by_size=dict(zip(PART_NAMES, self.sums / self.samples)))


def evaluate(args, rows, device):
    models = {
        MODELS[0]: load_dense(args.unet_checkpoint, BrickUNet, None, device),
        MODELS[1]: load_dense(args.joint_checkpoint, JointBrickUNet, "joint85_v1", device),
        MODELS[2]: load_detr(args.detr_checkpoint, device)[1],
    }
    truth = Composition()
    meters = {(stage, name): SetMetrics() for stage in ("before", "after") for name in models}
    compositions = {key: Composition() for key in meters}
    done = 0
    for inputs, references, targets in validation_batches(args.data, rows, args.batch_size):
        inputs = inputs.to(device)
        for _, type_ids, _ in targets:
            truth.add(type_ids)
        for name, model in models.items():
            decoded = predict_batch(model, name, inputs, args.threshold, args.min_votes)
            for bricks, reference, (target, _, _) in zip(decoded, references, targets):
                repaired, _ = shrink_bricks(bricks, priority="votes", anchor_mode="contained", on_unfit="drop")
                for stage, assembly in (("before", bricks), ("after", repaired)):
                    key = (stage, name)
                    # SetMetrics rasterizes the complete assembly anew for each call.
                    meters[key].update(assembly, target, reference)
                    compositions[key].add([b["type_id"] for b in assembly])
        done += len(targets)
        if done // 100 != (done - len(targets)) // 100 or done == len(rows):
            print(f"Evaluated {done:,}/{len(rows):,} validation structures", flush=True)

    results = {"validation_data": truth.result(), "before": {}, "after": {}}
    for (stage, name), meter in meters.items():
        metrics = meter.compute()
        results[stage][name] = {
            **{k: metrics[k] for k in ("overlapping_brick_count", "overlap_voxel_count", "missing_required_voxels")},
            **compositions[stage, name].result(),
        }
    return results


def plot_results(results, count, out):
    count_metrics = [
        ("overlapping_brick_count", "Bricks involved in overlaps", "Distinct bricks", "overlaps", 1),
        ("missing_required_voxels", "Gaps in required occupancy", "Uncovered required voxels", "gaps", 5),
    ]
    for metric, title, unit, stem, first in count_metrics:
        maximum = max(results[s][m][metric] for s in ("before", "after") for m in MODELS)
        for i, stage in enumerate(("before", "after")):
            fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
            values = [results[stage][m][metric] for m in MODELS]
            bars = ax.bar(MODELS, values, color=[COLORS[m] for m in MODELS], width=0.58)
            ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=4)
            ax.set(title=f"{title} {stage} audit repair\nTotal across {count:,} validation structures",
                   ylabel=unit, xlabel="Model", ylim=(0, max(1, maximum * 1.18)))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            fig.savefig(out / f"{first+i:02d}_{stem}_{stage}_audit.png", dpi=180)
            plt.close(fig)

    for i, stage in enumerate(("before", "after")):
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        groups = {**results[stage], TRUTH: results["validation_data"]}
        x = np.arange(len(FOOTPRINTS))
        width = 0.2
        for j, (label, stats) in enumerate(groups.items()):
            values = [stats["mean_percent_by_size"][size] for size in PART_NAMES]
            ax.bar(x + (j - 1.5) * width, values, width, label=label, color=COLORS[label])
        ax.set_xticks(x, PART_NAMES)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.set(title=f"Brick composition {stage} audit repair\nMean of per-structure percentages across {count:,} validation structures",
               xlabel="Oriented brick type (X × Y in studs)", ylabel="Mean share of bricks")
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
        fig.savefig(out / f"{3+i:02d}_composition_{stage}_audit.png", dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("/opt/dlami/nvme/brick-by-brick/prepared_joint85"),
                   help="Prepared dataset containing val.jsonl and sample archives")
    p.add_argument("--unet-checkpoint", type=Path, default=RUNS / "brick_unet_v1/best.pt")
    p.add_argument("--joint-checkpoint", type=Path, default=RUNS / "joint85_c32_wd1e3/best.pt")
    p.add_argument("--detr-checkpoint", type=Path, default=RUNS / "detr_c32_d128_v1/best.pt")
    p.add_argument("--out", type=Path, default=Path("brick_audits/validation_comparison"),
                   help="New or empty directory for the six PNGs and underlying numbers")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.5, help="Dense occupancy / DETR class probability cutoff")
    p.add_argument("--min-votes", type=int, default=1, help="Minimum valid voxel votes per dense-model brick")
    args = p.parse_args()
    if args.batch_size < 1 or args.min_votes < 1 or not 0 < args.threshold < 1:
        p.error("Require positive batch size and minimum votes, and a threshold strictly between 0 and 1")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error(f"Choose a new or empty output directory. {args.out} already contains results or is a file.")
    manifest = args.data / "val.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if not rows:
        p.error(f"Empty validation split in {manifest}")
    torch.set_num_threads(2)
    device = resolve_device(args.device, "fp32")
    results = evaluate(args, rows, device)
    summary = dict(validation_manifest=str(manifest.resolve()), structures=len(rows),
                   checkpoints={name: str(path.resolve()) for name, path in zip(MODELS, (
                       args.unet_checkpoint, args.joint_checkpoint, args.detr_checkpoint))},
                   threshold=args.threshold, dense_min_votes=args.min_votes,
                   repair=dict(priority="votes", anchor_mode="contained", on_unfit="drop"),
                   composition="Mean per-structure brick percentages by oriented X × Y footprint. Empty assemblies contribute zero for each type.",
                   **results)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_results(results, len(rows), args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved six validation graphs and summary.json in {args.out.resolve()}")


if __name__ == "__main__":
    main()
