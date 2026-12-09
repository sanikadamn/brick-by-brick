"""Build paper-ready figures from the overnight equivariance experiments."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path("artifacts/overnight_results")
OUT.mkdir(parents=True, exist_ok=True)
C = {"Independent U-Net": "#276799", "Joint85": "#bf5a18", "DETR": "#16816c"}
MODELS = ["Independent U-Net", "Joint85", "DETR"]

# val / test equivariance numbers
EQ = {
    "Independent U-Net": dict(err=(32.87, 32.40), iou=(0.857, 0.860), gstd=(10.98, 10.87)),
    "Joint85":           dict(err=(28.53, 28.20), iou=(0.984, 0.984), gstd=(3.18, 3.39)),
    "DETR":              dict(err=(73.41, 73.04), iou=(0.557, 0.563), gstd=(83.31, 82.18)),
}

# ---------- Figure 1: equivariance across architectures ----------
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3), layout="constrained")
x = np.arange(len(MODELS)); w = 0.36
labels = [m.replace("Independent ", "Indep. ") for m in MODELS]
for a, key, title, ylab in [
    (ax[0], "err", "Equivariance error (lower better)", "% voxels changing brick size\nunder 90° rotation"),
    (ax[1], "iou", "Occupancy self-consistency (higher better)", "Occupancy IoU after un-rotating"),
    (ax[2], "gstd", "Rotation robustness (lower better)", "Std of gaps across 4 orientations"),
]:
    v = [EQ[m][key][0] for m in MODELS]; t = [EQ[m][key][1] for m in MODELS]
    b1 = a.bar(x - w/2, v, w, label="val", color=[C[m] for m in MODELS])
    a.bar(x + w/2, t, w, label="test", color=[C[m] for m in MODELS], alpha=0.5, hatch="//")
    a.bar_label(b1, labels=[f"{u:.1f}" if key != "iou" else f"{u:.2f}" for u in v], padding=2, fontsize=8)
    a.set_xticks(x, labels, fontsize=8.5); a.set_title(title, fontsize=9.5)
    a.set_ylabel(ylab, fontsize=8.5)
    if key == "gstd":
        a.set_yscale("log")
    a.legend(fontsize=8, loc="upper left" if key != "iou" else "lower right")
fig.suptitle("Rotational equivariance of the three learned models (C4, 3011 val / 3512 test structures)", fontsize=11)
fig.savefig(OUT / "equivariance_models.pdf"); fig.savefig(OUT / "equivariance_models.png", dpi=170)
plt.close(fig)

# ---------- Figure 2: DETR D4-augmentation intervention ----------
# control (= baseline) vs augmented, matched 15-epoch budget
METRICS = [
    ("Equivariance\nerror (%)", 73.41, 60.19, False),
    ("Occupancy\nself-IoU", 0.557, 0.798, True),
    ("Gaps std over\norientations", 83.36, 12.26, False),
    ("Overlap std over\norientations", 53.15, 14.64, False),
    ("Composition std\n(pp)", 1.92, 0.95, False),
]
fig, ax = plt.subplots(figsize=(8.2, 3.6), layout="constrained")
x = np.arange(len(METRICS)); w = 0.38
ctrl = [m[1] for m in METRICS]; aug = [m[2] for m in METRICS]
# normalize each metric to the control value for a single comparable axis
cn = [1.0]*len(METRICS)
an = [a/c for (_, c, a, _) in [(n, c, a, h) for (n, c, a, h) in METRICS]]
b1 = ax.bar(x - w/2, cn, w, label="DETR fine-tune, no augmentation (control)", color="#9aa7b1")
b2 = ax.bar(x + w/2, an, w, label="DETR fine-tune + D4 augmentation", color="#16816c")
for i, (name, c, a, higher) in enumerate(METRICS):
    ax.text(i - w/2, cn[i] + 0.03, f"{c:.2f}" if c < 10 else f"{c:.0f}", ha="center", fontsize=7.5, color="#555")
    ax.text(i + w/2, an[i] + 0.03, f"{a:.2f}" if a < 10 else f"{a:.0f}", ha="center", fontsize=7.5, color="#16816c")
ax.axhline(1.0, color="#9aa7b1", lw=0.8, ls="--", zorder=0)
ax.set_xticks(x, [m[0] for m in METRICS], fontsize=8)
ax.set_ylabel("Relative to control (control = 1.0)")
ax.set_title("D4 rotation/flip augmentation improves DETR's rotational robustness\n"
             "(matched 15-epoch fine-tune; lower is better except occupancy self-IoU)", fontsize=10)
ax.legend(fontsize=8.5, loc="upper right")
ax.set_ylim(0, 1.62)
fig.savefig(OUT / "detr_augmentation.pdf"); fig.savefig(OUT / "detr_augmentation.png", dpi=170)
plt.close(fig)
print("wrote", list(OUT.glob("*.png")))
