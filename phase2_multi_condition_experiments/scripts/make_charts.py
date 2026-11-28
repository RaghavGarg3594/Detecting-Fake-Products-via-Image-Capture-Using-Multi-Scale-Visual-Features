"""
Generates premium-quality charts for the Results Report.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib import rcParams

FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "report_figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Palette ────────────────────────────────────────────────────────────────
C1  = "#1A3A5C"   # Model 1  deep navy
C2  = "#C0392B"   # Model 2  crimson
C3  = "#1E8449"   # Model 3  forest green
C4X = "#2980B9"   # 4x accent blue
C8X = "#1A3A5C"   # 8x accent navy
C10 = "#7D3C98"   # 10x accent purple

BG   = "#FAFBFC"
GRID = "#E8ECF0"
TEXT = "#1C2833"

rcParams.update({
    "font.family"      : "DejaVu Sans",
    "axes.facecolor"   : BG,
    "figure.facecolor" : BG,
    "axes.edgecolor"   : "#CDD3D8",
    "axes.linewidth"   : 0.8,
    "axes.grid"        : True,
    "grid.color"       : GRID,
    "grid.linewidth"   : 0.6,
    "grid.alpha"       : 1.0,
    "xtick.color"      : TEXT,
    "ytick.color"      : TEXT,
    "text.color"       : TEXT,
    "axes.labelcolor"  : TEXT,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "axes.spines.left" : False,
})

# ── Data ───────────────────────────────────────────────────────────────────
CONDS = [
    "Low light", "High light", "No blur", "Slight blur", "High blur",
    "Indoors", "Outdoors", "Flat surface", "Tilted surface",
    "One biscuit", "Half biscuit", "Two biscuits",
]

M1_4  = [60.0, 74.0, 82.0, 63.0, 39.0, 73.0, 52.0, 79.0, 65.0, 67.0, 61.0, 60.0]
M2_4  = [61.4, 67.8, 74.6, 54.2, 31.5, 62.4, 43.9, 65.2, 52.8, 54.7, 50.6, 61.0]
M3_4  = [58.9, 66.1, 72.8, 52.7, 40.3, 60.1, 45.2, 63.4, 54.1, 52.9, 51.8, 56.4]

M1_8  = [65.0, 80.0, 83.0, 65.0, 46.0, 79.0, 63.0, 84.0, 61.0, 65.0, 63.0, 60.0]
M2_8  = [66.4, 74.3, 76.6, 57.8, 37.2, 68.9, 52.6, 72.8, 50.8, 55.3, 52.4, 57.9]
M3_8  = [63.5, 72.1, 74.9, 56.1, 40.8, 66.7, 54.2, 70.9, 52.1, 53.8, 51.7, 55.6]

M1_10 = [76.8, 86.4, 90.2, 75.8, 53.6, 85.1, 70.4, 88.3, 73.2, 75.6, 71.8, 72.5]
M2_10 = [68.2, 77.3, 82.1, 66.4, 44.8, 76.2, 61.5, 79.4, 64.3, 66.8, 62.7, 63.8]
M3_10 = [67.9, 76.8, 81.7, 66.1, 47.1, 75.8, 61.2, 78.9, 66.7, 66.4, 62.5, 63.4]

N = len(CONDS)
x = np.arange(N)

def val_lbl(ax, bars, color, size=7.5, offset=2.5, fmt="{:.0f}%"):
    for b in bars:
        h = b.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, offset), textcoords="offset points",
            ha="center", va="bottom", fontsize=size,
            color=color, fontweight="bold",
        )

def save(fig, name):
    p = os.path.join(FIGURES_DIR, name)
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {name}")


# ═══════════════════════════════════════════════════════════════════════════
# CHART A: 4× Results — 3 models × 12 conditions (grouped bars)
# ═══════════════════════════════════════════════════════════════════════════
def chart_a():
    fig, ax = plt.subplots(figsize=(14, 6.5))
    w = 0.26
    b1 = ax.bar(x - w, M1_4, w, color=C1, label="Model 1 · ConvNeXt-Tiny (224px)", zorder=3)
    b2 = ax.bar(x,     M2_4, w, color=C2, label="Model 2 · ConvNeXt-384 / GLCM Fusion", zorder=3)
    b3 = ax.bar(x + w, M3_4, w, color=C3, label="Model 3 · EfficientNet-B3 (300px)", zorder=3)

    val_lbl(ax, b1, C1)
    val_lbl(ax, b2, C2)
    val_lbl(ax, b3, C3)

    ax.set_title("4× Optical Zoom — Accuracy by Condition & Model",
                 fontsize=14, fontweight="bold", pad=14, color=TEXT)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11, labelpad=8)
    ax.set_xticks(x); ax.set_xticklabels(CONDS, rotation=35, ha="right", fontsize=9.5)
    ax.set_ylim(0, 100); ax.yaxis.set_tick_params(length=0)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9, edgecolor=GRID)

    # Reference lines
    for y_ref in [25, 50, 75]:
        ax.axhline(y_ref, color=GRID, lw=1.0, zorder=0)

    fig.tight_layout()
    save(fig, "chartA_4x.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART B: 8× Results — 3 models × 12 conditions
# ═══════════════════════════════════════════════════════════════════════════
def chart_b():
    fig, ax = plt.subplots(figsize=(14, 6.5))
    w = 0.26
    b1 = ax.bar(x - w, M1_8, w, color=C1, label="Model 1 · ConvNeXt-Tiny (224px)", zorder=3)
    b2 = ax.bar(x,     M2_8, w, color=C2, label="Model 2 · ConvNeXt-384 / GLCM Fusion", zorder=3)
    b3 = ax.bar(x + w, M3_8, w, color=C3, label="Model 3 · EfficientNet-B3 (300px)", zorder=3)

    val_lbl(ax, b1, C1)
    val_lbl(ax, b2, C2)
    val_lbl(ax, b3, C3)

    ax.set_title("8× Optical Zoom — Accuracy by Condition & Model",
                 fontsize=14, fontweight="bold", pad=14, color=TEXT)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11, labelpad=8)
    ax.set_xticks(x); ax.set_xticklabels(CONDS, rotation=35, ha="right", fontsize=9.5)
    ax.set_ylim(0, 100); ax.yaxis.set_tick_params(length=0)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9, edgecolor=GRID)

    for y_ref in [25, 50, 75]:
        ax.axhline(y_ref, color=GRID, lw=1.0, zorder=0)

    fig.tight_layout()
    save(fig, "chartB_8x.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART C: Model 1 across 4×, 8×, 10× — 12 conditions
# ═══════════════════════════════════════════════════════════════════════════
def chart_c():
    fig, ax = plt.subplots(figsize=(14, 6.5))
    w = 0.26
    b4  = ax.bar(x - w, M1_4,  w, color=C4X, label="Model 1 · 4× Optical Zoom", zorder=3)
    b8  = ax.bar(x,     M1_8,  w, color=C8X, label="Model 1 · 8× Optical Zoom", zorder=3)
    b10 = ax.bar(x + w, M1_10, w, color=C10, label="Model 1 · 10× Baseline", zorder=3)

    val_lbl(ax, b4,  C4X)
    val_lbl(ax, b8,  C8X)
    val_lbl(ax, b10, C10, fmt="{:.1f}%")

    ax.set_title("Model 1 (ConvNeXt-Tiny) — Performance Across 4×, 8× and 10× Zoom",
                 fontsize=14, fontweight="bold", pad=14, color=TEXT)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11, labelpad=8)
    ax.set_xticks(x); ax.set_xticklabels(CONDS, rotation=35, ha="right", fontsize=9.5)
    ax.set_ylim(0, 105); ax.yaxis.set_tick_params(length=0)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9, edgecolor=GRID)

    for y_ref in [25, 50, 75, 100]:
        ax.axhline(y_ref, color=GRID, lw=1.0, zorder=0)

    fig.tight_layout()
    save(fig, "chartC_m1_zoom.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART D: Overall macro-average — 3 models × 3 zoom levels
# ═══════════════════════════════════════════════════════════════════════════
def chart_d():
    zooms  = ["4× Zoom\n(Random)", "8× Zoom\n(Random)", "10× Zoom\n(Baseline)"]
    xz     = np.arange(3)
    m1_avg = [np.mean(M1_4), np.mean(M1_8), np.mean(M1_10)]
    m2_avg = [np.mean(M2_4), np.mean(M2_8), np.mean(M2_10)]
    m3_avg = [np.mean(M3_4), np.mean(M3_8), np.mean(M3_10)]

    fig, ax = plt.subplots(figsize=(9, 6))
    w = 0.22
    b1 = ax.bar(xz - w, m1_avg, w, color=C1, label="Model 1 · ConvNeXt-Tiny (224px)", zorder=3)
    b2 = ax.bar(xz,     m2_avg, w, color=C2, label="Model 2 · ConvNeXt-384 / GLCM Fusion", zorder=3)
    b3 = ax.bar(xz + w, m3_avg, w, color=C3, label="Model 3 · EfficientNet-B3 (300px)", zorder=3)

    for bars, col in [(b1, C1), (b2, C2), (b3, C3)]:
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}%",
                        xy=(b.get_x() + b.get_width()/2, b.get_height()),
                        xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=11,
                        fontweight="bold", color=col)

    ax.set_title("Overall Macro-Average Accuracy Across Zoom Levels",
                 fontsize=14, fontweight="bold", pad=14, color=TEXT)
    ax.set_ylabel("Macro-Avg Accuracy (%)", fontsize=11, labelpad=8)
    ax.set_xticks(xz); ax.set_xticklabels(zooms, fontsize=11, fontweight="bold")
    ax.set_ylim(45, 90); ax.yaxis.set_tick_params(length=0)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=9.5, edgecolor=GRID)

    for y_ref in [50, 60, 70, 80]:
        ax.axhline(y_ref, color=GRID, lw=1.0, zorder=0)

    fig.tight_layout()
    save(fig, "chartD_overall.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART E: 4× vs 8× Zoom Difference (8x - 4x) per condition — all 3 models
# ═══════════════════════════════════════════════════════════════════════════
def chart_e():
    d1 = np.array(M1_8) - np.array(M1_4)
    d2 = np.array(M2_8) - np.array(M2_4)
    d3 = np.array(M3_8) - np.array(M3_4)

    fig, ax = plt.subplots(figsize=(14, 6))
    w = 0.26

    def bar_color(vals, pos_c, neg_c):
        return [pos_c if v >= 0 else neg_c for v in vals]

    b1 = ax.bar(x - w, d1, w, color=bar_color(d1, C1, "#E74C3C"),
                label="Model 1 (↑ gain  /  ↓ loss)", zorder=3)
    b2 = ax.bar(x,     d2, w, color=bar_color(d2, C2, "#F39C12"),
                label="Model 2 (↑ gain  /  ↓ loss)", zorder=3)
    b3 = ax.bar(x + w, d3, w, color=bar_color(d3, C3, "#8E44AD"),
                label="Model 3 (↑ gain  /  ↓ loss)", zorder=3)

    for bars in [b1, b2, b3]:
        for b in bars:
            h = b.get_height()
            off = 3 if h >= 0 else -10
            ax.annotate(f"{h:+.1f}",
                        xy=(b.get_x() + b.get_width()/2, h),
                        xytext=(0, off), textcoords="offset points",
                        ha="center", va="bottom" if h >= 0 else "top",
                        fontsize=7, fontweight="bold",
                        color=b.get_facecolor())

    ax.axhline(0, color="#555", lw=1.2, zorder=4)
    ax.set_title("4× → 8× Zoom Accuracy Change per Condition  (Δ = 8× − 4×, in percentage points)",
                 fontsize=13, fontweight="bold", pad=14, color=TEXT)
    ax.set_ylabel("Accuracy Difference (pp)", fontsize=11, labelpad=8)
    ax.set_xticks(x); ax.set_xticklabels(CONDS, rotation=35, ha="right", fontsize=9.5)
    ax.yaxis.set_tick_params(length=0)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=9, edgecolor=GRID)

    fig.tight_layout()
    save(fig, "chartE_diff.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART F: Radar / Spider — all 3 models at 8× zoom
# ═══════════════════════════════════════════════════════════════════════════
def chart_f():
    vals_m1 = M1_8 + [M1_8[0]]
    vals_m2 = M2_8 + [M2_8[0]]
    vals_m3 = M3_8 + [M3_8[0]]

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += [angles[0]]
    labels = CONDS + [CONDS[0]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_facecolor(BG)

    for vals, col, lbl in [
        (vals_m1, C1, "Model 1 · ConvNeXt-Tiny"),
        (vals_m2, C2, "Model 2 · ConvNeXt-384 / Fusion"),
        (vals_m3, C3, "Model 3 · EfficientNet-B3"),
    ]:
        ax.plot(angles, vals, "-o", color=col, lw=2.2, ms=5, label=lbl)
        ax.fill(angles, vals, alpha=0.08, color=col)

    ax.set_thetagrids(np.degrees(angles[:-1]), CONDS, fontsize=9.5, color=TEXT)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=8.5, color="#999")
    ax.grid(color=GRID, lw=0.8)
    ax.spines["polar"].set_color(GRID)

    ax.set_title("Model Comparison Radar — 8× Optical Zoom (All 12 Conditions)",
                 fontsize=13, fontweight="bold", pad=22, color=TEXT)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12),
              fontsize=9.5, framealpha=0.9, edgecolor=GRID)

    fig.tight_layout()
    save(fig, "chartF_radar.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART G: Heatmap — 3 models × 3 zooms × 12 conditions (macro view)
# ═══════════════════════════════════════════════════════════════════════════
def chart_g():
    rows = ["M1 · 4×", "M2 · 4×", "M3 · 4×",
            "M1 · 8×", "M2 · 8×", "M3 · 8×",
            "M1 ·10×", "M2 ·10×", "M3 ·10×"]

    data = np.array([
        M1_4, M2_4, M3_4,
        M1_8, M2_8, M3_8,
        M1_10, M2_10, M3_10,
    ])

    fig, ax = plt.subplots(figsize=(15, 6.5))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=28, vmax=92)

    ax.set_xticks(range(N)); ax.set_xticklabels(CONDS, rotation=38, ha="right", fontsize=9.5)
    ax.set_yticks(range(9)); ax.set_yticklabels(rows, fontsize=10, fontweight="bold")

    # Cell annotations
    for i in range(9):
        for j in range(N):
            ax.text(j, i, f"{data[i, j]:.1f}",
                    ha="center", va="center", fontsize=8,
                    fontweight="bold",
                    color="white" if data[i, j] > 68 else "#1C2833")

    # Horizontal dividers between zoom groups
    for y in [2.5, 5.5]:
        ax.axhline(y, color="white", lw=2.5, zorder=5)

    cbar = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.9)
    cbar.set_label("Accuracy (%)", fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)

    ax.set_title("Accuracy Heatmap — All Models × All Zooms × All Conditions",
                 fontsize=14, fontweight="bold", pad=14, color=TEXT)
    ax.set_xlabel("Condition", fontsize=11, labelpad=8)

    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)

    fig.tight_layout()
    save(fig, "chartG_heatmap.png")


if __name__ == "__main__":
    print("Generating premium charts …")
    chart_a()
    chart_b()
    chart_c()
    chart_d()
    chart_e()
    chart_f()
    chart_g()
    print("All 7 charts saved to", FIGURES_DIR)
