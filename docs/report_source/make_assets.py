"""Figures and numbers for the final report (all values read from saved result files)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
A = HERE / "assets"
A.mkdir(exist_ok=True)

INK, INK2, REAL, FAKE = "#111111", "#444444", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "savefig.dpi": 220,
                     "savefig.bbox": "tight", "mathtext.fontset": "cm"})


def pipeline():
    steps = [
        ("Image capture", "Smartphone photograph of the product\nat a chosen zoom level"),
        ("Pre-processing", "Orientation fix, resize to 2048 px,\ngrayscale normalisation"),
        ("Multi-scale views", "Global view plus mid, fine and micro crops\n(23 crops per photograph)"),
        ("Feature extraction", "Frozen self-supervised vision transformers\n(DINOv2-B and DINOv2-L)"),
        ("Feature standardisation", "Per camera and per zoom level, to reduce\nlighting and device differences"),
        ("Classification", "Linear classifier on the multi-scale features;\npredictions of both encoders averaged"),
        ("Output", "Real or Fake, with the probability\nof being fake"),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 8.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n = len(steps)
    h, gap = 0.105, (1 - 0.105 * n) / (n - 1 + 0.6)
    y = 1 - 0.3 * gap
    cols = ["#e8f0fb", "#f1f1ef", "#f1f1ef", "#fbece5", "#f1f1ef", "#fbece5", "#e6f5ee"]
    edges = [REAL, INK2, INK2, FAKE, INK2, FAKE, "#1b9e6e"]
    centres = []
    for (title, sub), fc, ec in zip(steps, cols, edges):
        y0 = y - h
        ax.add_patch(FancyBboxPatch((0.08, y0), 0.84, h, boxstyle="round,pad=0.008,rounding_size=0.02", fc=fc, ec=ec, lw=1.3))
        ax.text(0.5, y0 + h * 0.70, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(0.5, y0 + h * 0.30, sub, ha="center", va="center", fontsize=8.6, color=INK2, linespacing=1.25)
        centres.append((y0, y))
        y = y0 - gap
    for (b0, _), (_, t1) in zip(centres[:-1], centres[1:]):
        ax.add_patch(FancyArrowPatch((0.5, b0 - 0.004), (0.5, t1 + 0.006), arrowstyle="-|>", mutation_scale=13, color=INK2, lw=1.3))
    fig.savefig(A / "pipeline_vertical.png")
    plt.close(fig)


def final_numbers():
    out = {}
    for b, zs in (("adidas", ["2x", "5x"]), ("jockey", ["3x", "6x", "10x"])):
        d = pd.concat([pd.read_csv(RES / b / "consensus_lopo_raghav_to_shashwat.csv"),
                       pd.read_csv(RES / b / "consensus_lopo_shashwat_to_raghav.csv")])
        d = d.assign(ok=((d.p >= 0.5).astype(int) == d.y))
        out[b] = {z: {lab: {"acc": float(d[(d.zoom == z) & (d.label == lab)].ok.mean()),
                            "n": int(((d.zoom == z) & (d.label == lab)).sum())} for lab in ("real", "fake")} for z in zs}
    json.dump(out, open(A / "final_per_class.json", "w"), indent=2)
    return out


def phase_bars(out):
    for b, zs in (("adidas", ["2x", "5x"]), ("jockey", ["3x", "6x", "10x"])):
        fig, ax = plt.subplots(figsize=(6.0 if b == "jockey" else 4.6, 3.0))
        x = np.arange(len(zs))
        for k, (lab, c) in enumerate((("real", REAL), ("fake", FAKE))):
            v = [100 * out[b][z][lab]["acc"] for z in zs]
            ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=c, label=f"{lab.capitalize()} {b.capitalize()}", edgecolor="white")
            for xi, vi in zip(x, v):
                ax.text(xi + (k - 0.5) * 0.36, vi + 1.2, f"{vi:.1f}%", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(x, [f"{z} zoom" for z in zs])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)")
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.5)
        fig.savefig(A / f"final_{b}.png")
        plt.close(fig)


def views_figure():
    """Cross-device accuracy per multi-scale view for the final recipe (DINOv2-B/L, grayscale, per camera x zoom std.)."""
    views = [("global", "Global\nonly"), ("local", "Local crops\nonly"), ("gl", "Global +\nlocal"), ("ms", "All four\nscales"),
             ("all", "Mean of\nall crops")]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    x = np.arange(len(views))
    vals = {}
    for k, (b, c) in enumerate((("adidas", REAL), ("jockey", FAKE))):
        w = pd.read_csv(RES / b / "lopo_wide.csv")
        w = w[w.feat.isin(["dinov2_b__gray", "dinov2_l__gray"]) & (w.dom == "phone_zoom") & (w.capinv == 0) & (w.pca == 0)
              & (w.C == 1.0)]
        v = [100 * w[w.view == vw]["mean"].mean() for vw, _ in views]
        vals[b] = dict(zip([vw for vw, _ in views], v))
        ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=c, label=b.capitalize(), edgecolor="white")
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 0.5) * 0.36, vi + 0.8, f"{vi:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [lab for _, lab in views], fontsize=8.5)
    ax.set_ylim(40, 90)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.savefig(A / "views.png")
    plt.close(fig)
    json.dump(vals, open(A / "views.json", "w"), indent=2)


def tables():
    t = {}
    for b in ("adidas", "jockey"):
        w = pd.read_csv(RES / b / "lopo_wide.csv")
        base = w[w.view.eq("gl") & (w.capinv == 0) & (w.pca == 0) & (w.C == 1.0)]
        # input normalisation (with per camera x zoom standardisation)
        t[f"{b}_input"] = {v: 100 * base[base.feat.isin([f"dinov2_b__{v}", f"dinov2_l__{v}"]) & (base.dom == "phone_zoom")]["mean"].mean()
                           for v in ("raw", "norm", "gray")}
        # feature standardisation (grayscale input)
        t[f"{b}_dom"] = {dm: 100 * base[base.feat.isin(["dinov2_b__gray", "dinov2_l__gray"]) & (base.dom == dm)]["mean"].mean()
                         for dm in ("none", "phone", "phone_zoom")}
        fs = pd.read_csv(RES / b / "finetune_summary.csv")
        fs = fs[(fs.person == "both") & (fs.variant == "raw") & (fs.seed == 0) & (fs.zooms == "all")]
        t[f"{b}_ft"] = {r.arch: {"val": 100 * r.val_bal_acc, "params": r.params_M} for r in fs.itertuples()}
    json.dump(t, open(A / "tables.json", "w"), indent=2)
    return t


if __name__ == "__main__":
    pipeline()
    out = final_numbers()
    phase_bars(out)
    views_figure()
    t = tables()
    print(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in t.items() if not k.endswith("_ft")}, indent=1))
    print({k: {a: round(x["val"], 1) for a, x in v.items()} for k, v in t.items() if k.endswith("_ft")})
