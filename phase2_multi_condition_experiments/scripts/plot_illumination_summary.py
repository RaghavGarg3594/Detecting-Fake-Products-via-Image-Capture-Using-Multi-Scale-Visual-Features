"""
Generate Publication-Quality Visualization of Illumination Robustness Results
"""

import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)

palette = {
    "baseline": "#4A6FA5",
    "shift_cotf": "#E67E22",
    "shift_alb": "#E74C3C",
    "retrain_cotf": "#27AE60",
    "retrain_eff": "#2ECC71",
    "ensemble": "#8E44AD"
}

# ─────────────────────────────────────────────────────────────────────────────
# Subplot 1: 10x Dataset (Lab Sequence) Comparison across Methods
# ─────────────────────────────────────────────────────────────────────────────
ax1 = axes[0]
bars_10x = [
    ("Baseline\n(ConvNeXt)", 85.14, palette["baseline"]),
    ("CoTF Shift\n(Inference Only)", 47.30, palette["shift_cotf"]),
    ("Albedo Shift\n(Inference Only)", 32.43, palette["shift_alb"]),
    ("CoTF Retrained\n(EfficientNet)", 78.38, palette["retrain_eff"]),
    ("CoTF Retrained\n(ConvNeXt)", 89.19, palette["retrain_cotf"]),
    ("CoTF Retrained\n(Ensemble)", 86.49, palette["ensemble"]),
]

labels1 = [b[0] for b in bars_10x]
vals1   = [b[1] for b in bars_10x]
cols1   = [b[2] for b in bars_10x]

bars1 = ax1.bar(range(len(vals1)), vals1, color=cols1, width=0.55, edgecolor="black", linewidth=0.8)
ax1.set_xticks(range(len(vals1)))
ax1.set_xticklabels(labels1, fontsize=9, fontweight="bold")
ax1.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
ax1.set_ylim(0, 100)
ax1.set_title("10× Dataset Baseline (74 Photos)\nImpact of Illumination Transforms & Retraining", fontsize=12, fontweight="bold", pad=12)
ax1.axhline(85.14, color="#2C3E50", linestyle="--", linewidth=1.2, alpha=0.7, label="Original Baseline (85.14%)")

for bar in bars1:
    y = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., y + 1.5, f"{y:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

ax1.legend(loc="upper left", framealpha=0.9, fontsize=9)

# ─────────────────────────────────────────────────────────────────────────────
# Subplot 2: Full Test Set (309 Photos) Retraining Gains
# ─────────────────────────────────────────────────────────────────────────────
ax2 = axes[1]
models = ["ConvNeXt-Tiny\n(224px)", "EfficientNet-B3\n(300px)", "Ensemble\n(CoTF)"]
baseline_accs = [92.56, 88.03, 93.85]
retrained_accs = [95.15, 91.91, 94.17]

x = np.arange(len(models))
w = 0.32

r1 = ax2.bar(x - w/2, baseline_accs, w, label="Baseline (Raw Images)", color="#34495E", edgecolor="black", linewidth=0.8)
r2 = ax2.bar(x + w/2, retrained_accs, w, label="CoTF Retrained (Sumit Protocol)", color="#27AE60", edgecolor="black", linewidth=0.8)

ax2.set_xticks(x)
ax2.set_xticklabels(models, fontsize=10, fontweight="bold")
ax2.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
ax2.set_ylim(70, 102)
ax2.set_title("Full Test Set (309 Photos)\nBaseline vs. CoTF Exposure-Corrected Retraining", fontsize=12, fontweight="bold", pad=12)

for bar in r1:
    y = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., y + 0.8, f"{y:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
for bar in r2:
    y = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., y + 0.8, f"{y:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E8449")

# Delta annotations
ax2.annotate("+2.59 pp", xy=(0 + w/2, 95.15), xytext=(0 + w/2, 98.5),
             ha="center", fontsize=9, fontweight="bold", color="#1E8449",
             arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.2))
ax2.annotate("+3.88 pp", xy=(1 + w/2, 91.91), xytext=(1 + w/2, 95.5),
             ha="center", fontsize=9, fontweight="bold", color="#1E8449",
             arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.2))

ax2.legend(loc="lower right", framealpha=0.9, fontsize=9.5)

# ─────────────────────────────────────────────────────────────────────────────
# Subplot 3: Per-Class F1 Score Comparison (10x Dataset)
# ─────────────────────────────────────────────────────────────────────────────
ax3 = axes[2]
classes = ["Fresh (New)", "Staling (Mid)", "Stale (Old)"]
f1_base = [72.2, 81.6, 95.2]
f1_cotf = [81.0, 92.7, 92.3]

x3 = np.arange(len(classes))
r3_1 = ax3.bar(x3 - w/2, f1_base, w, label="ConvNeXt Baseline", color="#7F8C8D", edgecolor="black", linewidth=0.8)
r3_2 = ax3.bar(x3 + w/2, f1_cotf, w, label="ConvNeXt + CoTF Retrained", color="#2980B9", edgecolor="black", linewidth=0.8)

ax3.set_xticks(x3)
ax3.set_xticklabels(classes, fontsize=10, fontweight="bold")
ax3.set_ylabel("F1 Score (%)", fontsize=11, fontweight="bold")
ax3.set_ylim(50, 105)
ax3.set_title("10× Dataset Per-Class F1 Scores\nMassive Recovery on Fresh & Mid Biscuits", fontsize=12, fontweight="bold", pad=12)

for bar in r3_1:
    y = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., y + 1.2, f"{y:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
for bar in r3_2:
    y = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., y + 1.2, f"{y:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1B4F72")

ax3.annotate("+8.8 pp", xy=(0 + w/2, 81.0), xytext=(0 + w/2, 86.5),
             ha="center", fontsize=9, fontweight="bold", color="#1B4F72",
             arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.2))
ax3.annotate("+11.1 pp", xy=(1 + w/2, 92.7), xytext=(1 + w/2, 98.0),
             ha="center", fontsize=9, fontweight="bold", color="#1B4F72",
             arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.2))

ax3.legend(loc="lower right", framealpha=0.9, fontsize=9.5)

plt.tight_layout()
from pathlib import Path
fig.savefig(Path(__file__).resolve().parents[1] / "results" / "illumination_robust" / "illumination_study_summary.png",
            dpi=300, bbox_inches="tight")
print("✓ Saved chart to results/illumination_robust/illumination_study_summary.png")
