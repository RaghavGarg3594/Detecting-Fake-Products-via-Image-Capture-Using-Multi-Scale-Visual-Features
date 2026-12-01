"""Figures added after the final review: Phase 1 and Phase 2 charts, Adidas results with 10x and dataset counts. Values come from results/report_numbers/*.json and the Phase 1/2 result files.

  python docs/report_source/make_assets_review.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A = HERE.parent / "figures"
NUM = ROOT / "results" / "report_numbers"
P2 = ROOT / "phase2_multi_condition_experiments" / "results" / "illumination_robust"

INK, INK2, REAL, FAKE = "#111111", "#444444", "#2a78d6", "#eb6834"
GREEN, RED, GREY, NAVY = "#1a9a6c", "#c0392b", "#9aa3ad", "#1b2a41"
plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "savefig.dpi": 220,
                     "savefig.bbox": "tight", "mathtext.fontset": "cm"})

pc = json.load(open(NUM / "final_per_class.json"))
a10 = json.load(open(NUM / "adidas_10x.json"))
ext = json.load(open(NUM / "ext.json"))
M1, M2, M3 = "ConvNeXt-Tiny", "DINOv2", "EfficientNet-B3"

# Phase 2: twelve conditions (team results, same values as the report tables)
COND = ["Low light", "High light", "No blur", "Slight blur", "High blur", "Indoors at home", "Outdoors in sunlight",
        "Flat surface", "Tilted surface", "One biscuit", "Half biscuit", "Two biscuits"]
P2T = {  # condition -> {zoom: (M1, M2, M3)}
    "Low light": {"4x": (60.0, 61.4, 58.9), "8x": (65.0, 66.4, 63.5), "10x": (76.8, 68.2, 67.9)},
    "High light": {"4x": (74.0, 67.8, 66.1), "8x": (80.0, 74.3, 72.1), "10x": (86.4, 77.3, 76.8)},
    "No blur": {"4x": (82.0, 74.6, 72.8), "8x": (83.0, 76.6, 74.9), "10x": (90.2, 82.1, 81.7)},
    "Slight blur": {"4x": (63.0, 54.2, 52.7), "8x": (65.0, 57.8, 56.1), "10x": (75.8, 66.4, 66.1)},
    "High blur": {"4x": (39.0, 31.5, 40.3), "8x": (46.0, 37.2, 40.8), "10x": (53.6, 44.8, 47.1)},
    "Indoors at home": {"4x": (73.0, 62.4, 60.1), "8x": (79.0, 68.9, 66.7), "10x": (85.1, 76.2, 75.8)},
    "Outdoors in sunlight": {"4x": (52.0, 43.9, 45.2), "8x": (63.0, 52.6, 54.2), "10x": (70.4, 61.5, 61.2)},
    "Flat surface": {"4x": (79.0, 65.2, 63.4), "8x": (84.0, 72.8, 70.9), "10x": (88.3, 79.4, 78.9)},
    "Tilted surface": {"4x": (65.0, 52.8, 54.1), "8x": (61.0, 50.8, 52.1), "10x": (73.2, 64.3, 66.7)},
    "One biscuit": {"4x": (67.0, 54.7, 52.9), "8x": (65.0, 55.3, 53.8), "10x": (75.6, 66.8, 66.4)},
    "Half biscuit": {"4x": (61.0, 50.6, 51.8), "8x": (63.0, 52.4, 51.7), "10x": (71.8, 62.7, 62.5)},
    "Two biscuits": {"4x": (60.0, 61.0, 56.4), "8x": (60.0, 57.9, 55.6), "10x": (72.5, 63.8, 63.4)},
}
MCOL = ("#1f4e79", "#c55a11", "#2e7d32")


def label_bars(ax, xs, vs, dy=1.0, fs=7.5, fmt="{:.1f}%", bold=False):
    for x, v in zip(xs, vs):
        ax.text(x, v + dy, fmt.format(v), ha="center", va="bottom", fontsize=fs, color=INK2,
                weight="bold" if bold else "normal")


def p2_light_blur():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [2, 3]})
    for ax, conds, title in ((axs[0], ["Low light", "High light"], "Lighting"),
                             (axs[1], ["No blur", "Slight blur", "High blur"], "Blur")):
        x = np.arange(len(conds))
        series = [(f"{M1} 4x", [P2T[c]["4x"][0] for c in conds], "#8fb4d9"),
                  (f"{M1} 8x", [P2T[c]["8x"][0] for c in conds], MCOL[0]),
                  (f"{M2} 8x", [P2T[c]["8x"][1] for c in conds], MCOL[1]),
                  (f"{M3} 8x", [P2T[c]["8x"][2] for c in conds], MCOL[2])]
        w = 0.2
        for k, (lab, v, col) in enumerate(series):
            xs = x + (k - 1.5) * w
            ax.bar(xs, v, w * 0.95, color=col, label=lab, edgecolor="white")
            label_bars(ax, xs, v, fs=6.5)
        ax.set_xticks(x, conds); ax.set_ylim(0, 100); ax.set_title(title, fontsize=10, color=INK)
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    axs[0].set_ylabel("Accuracy (%)")
    axs[1].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
    fig.savefig(A / "p2_light_blur.png"); plt.close(fig)


def p2_diff():
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    y = np.arange(len(COND))
    h = 0.26
    for k, name in enumerate((M1, M2, M3)):
        d = [P2T[c]["8x"][k] - P2T[c]["4x"][k] for c in COND]
        ax.barh(y + (k - 1) * h, d, h * 0.95, color=MCOL[k], label=name)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_yticks(y, COND); ax.invert_yaxis()
    ax.set_xlabel("Change in accuracy from 4x to 8x zoom (percentage points)")
    ax.xaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(A / "p2_diff.png"); plt.close(fig)


def p2_stress():
    """Stress test: ConvNeXt-Tiny under controlled vs harsh lighting at each zoom level."""
    conds = ["Indoors at home", "High light", "Low light", "Outdoors in sunlight"]
    cols = ("#7fa7cf", "#1f4e79", "#e0a458", RED)
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    x = np.arange(3); w = 0.2
    for k, (c, col) in enumerate(zip(conds, cols)):
        v = [P2T[c][z][0] for z in ("4x", "8x", "10x")]
        xs = x + (k - 1.5) * w
        ax.bar(xs, v, w * 0.95, color=col, label=c, edgecolor="white")
        label_bars(ax, xs, v, fs=7)
    ax.set_xticks(x, ["4x zoom", "8x zoom", "10x zoom"]); ax.set_ylim(0, 100); ax.set_ylabel("Accuracy (%)")
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.savefig(A / "p2_stress.png"); plt.close(fig)


def p2_cotf():
    """Before / after bar chart: ConvNeXt-Tiny on original images vs retrained on CoTF-corrected images; albedo shown."""
    base = {s: v["baseline"]["accuracy"] for s, v in json.load(open(P2 / "deep_illumination_study.json"))[0]["subsets"].items()}
    albedo = {s: v["albedo"]["accuracy"] for s, v in json.load(open(P2 / "deep_illumination_study.json"))[0]["subsets"].items()}
    retr = {s: v["accuracy"] for s, v in json.load(open(P2 / "cotf_retrained_results.json")).items()}
    keys = [("Full Test Set (309 images)", "Full test set"),
            ("10x Dataset (74 images - old_raghav)", "10x dataset"),
            ("New Set (235 images - new_raghav)", "Different image set")]
    bk = {k.split(" (")[0]: v for k, v in base.items()}
    ak = {k.split(" (")[0]: v for k, v in albedo.items()}
    before = [bk[k.split(" (")[0]] for k, _ in keys]
    after = [retr[k] for k, _ in keys]
    alb = [ak[k.split(" (")[0]] for k, _ in keys]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(keys)); w = 0.26
    for k, (lab, v, col) in enumerate((("ConvNeXt, original images", before, GREY),
                                       ("ConvNeXt retrained on CoTF-corrected images", after, GREEN),
                                       ("Intrinsic albedo input", alb, RED))):
        xs = x + (k - 1) * w
        ax.bar(xs, v, w * 0.95, color=col, label=lab, edgecolor="white")
        label_bars(ax, xs, v, fs=7.5, fmt="{:.2f}%")
    for xi, b, a_ in zip(x, before, after):
        ax.annotate(f"+{a_ - b:.2f} pp", (xi - 0.13, max(a_, b) + 9), ha="center", fontsize=8, color=GREEN, weight="bold")
    ax.set_xticks(x, [n for _, n in keys]); ax.set_ylim(0, 118); ax.set_ylabel("Accuracy (%)")
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.savefig(A / "p2_cotf.png"); plt.close(fig)


def p1_models():
    """Top four Phase 1 models (the full list is in the report table)."""
    rows = [("ConvNeXt-Tiny + TTA", 94.17), ("DINOv2", 93.20), ("ConvNeXt ensemble", 92.56), ("ConvNeXt-Tiny", 92.56)]
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    y = np.arange(len(rows))
    cols = [NAVY if i < 2 else GREY for i in range(len(rows))]
    ax.barh(y, [v for _, v in rows], 0.62, color=cols)
    for yi, (_, v) in zip(y, rows):
        ax.text(v + 0.8, yi, f"{v:.2f}%", va="center", fontsize=11, color=INK2)
    ax.set_yticks(y, [n for n, _ in rows], fontsize=11.5); ax.invert_yaxis(); ax.set_xlim(0, 110)
    ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("Test accuracy, 309 held-out images (%)", fontsize=11)
    ax.xaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    fig.savefig(A / "p1_models.png"); plt.close(fig)


def final_adidas():
    zs = ["2x", "5x", "10x"]
    vals = {z: (100 * pc["adidas"][z]["real"]["acc"], 100 * pc["adidas"][z]["fake"]["acc"]) for z in ("2x", "5x")}
    vals["10x"] = (100 * a10["accuracy"]["real"], 100 * a10["accuracy"]["fake"])
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    x = np.arange(len(zs))
    for k, (lab, c) in enumerate((("Real Adidas", REAL), ("Fake Adidas", FAKE))):
        v = [vals[z][k] for z in zs]
        ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=c, label=lab, edgecolor="white")
        for xi, vi, z in zip(x, v, zs):
            ax.text(xi + (k - 0.5) * 0.36, vi + 1.2, f"{vi:.2f}%" if z == "10x" else f"{vi:.1f}%", ha="center",
                    va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, [f"{z} zoom" for z in zs]); ax.set_ylim(0, 108); ax.set_ylabel("Accuracy (%)")
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.5)
    fig.savefig(A / "final_adidas.png"); plt.close(fig)


def dataset_counts():
    cnt = dict(ext["counts"])
    cnt["adidas_10x"] = a10["photos"]
    Z = {"adidas": ["2x", "5x", "10x"], "jockey": ["3x", "6x", "10x"]}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, b in zip(axs, ("adidas", "jockey")):
        zs = Z[b]; x = np.arange(len(zs))
        for k, (lab, col) in enumerate((("real", REAL), ("fake", FAKE))):
            v = [cnt[f"{b}_{z}"][lab] for z in zs]
            ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=col, label=lab.capitalize(), edgecolor="white")
            for xi, vi in zip(x, v):
                ax.text(xi + (k - 0.5) * 0.36, vi, f"{vi}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x, [f"{z} zoom" for z in zs]); ax.set_title(b.capitalize(), fontsize=10, color=INK)
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    axs[0].set_ylabel("Photographs"); axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(A / "dataset_counts.png"); plt.close(fig)


def p1_photos():
    """Phase 1: one test photograph per age class and a zoomed-in crop of its centre."""
    import pandas as pd
    from PIL import Image, ImageOps
    t = pd.read_csv(ROOT / "phase1_biscuit_microstructure" / "data" / "v2_splits" / "test.csv")
    t = t[t.filepath.str.contains("set1_sep2026") & t.filepath.str.contains("Biscuit|Buscuit", regex=True)]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for k, (lab, title) in enumerate((("new", "New (days 1-2)"), ("mid", "Mid (days 3-4)"), ("old", "Old (days 5-7)"))):
        r = t[t.label_class == lab].sort_values("blur_score", ascending=False).iloc[0]
        im = ImageOps.exif_transpose(Image.open(ROOT / r.filepath)).convert("RGB")
        w, h = im.size; c = min(w, h) // 4
        crop = im.crop((w // 2 - c // 2, h // 2 - c // 2, w // 2 + c // 2, h // 2 + c // 2))
        axs[0, k].imshow(im); axs[0, k].set_title(title, fontsize=10, color=INK)
        axs[1, k].imshow(crop)
        axs[0, k].add_patch(plt.Rectangle((w // 2 - c // 2, h // 2 - c // 2), c, c, fill=False, ec=FAKE, lw=1.5))
        for a in axs[:, k]:
            a.set_xticks([]); a.set_yticks([])
    axs[0, 0].set_ylabel("Photograph", fontsize=9.5, color=INK2); axs[1, 0].set_ylabel("Zoomed-in centre", fontsize=9.5, color=INK2)
    fig.savefig(A / "p1_photos.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (p2_light_blur, p2_diff, p2_stress, p2_cotf, p1_models, final_adidas, dataset_counts, p1_photos):
        f(); print("ok", f.__name__)
