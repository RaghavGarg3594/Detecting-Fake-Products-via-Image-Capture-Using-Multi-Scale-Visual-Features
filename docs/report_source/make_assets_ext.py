"""Additional figures and numbers for the extended final report (all values read from saved result files)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.fakeprod.common import SCALES, apply_variant, crop_boxes, load_cached  # noqa: E402

RES = ROOT / "results"
A = HERE / "assets"
INK, INK2, REAL, FAKE, GREEN = "#111111", "#444444", "#2a78d6", "#eb6834", "#1b9e6e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "savefig.dpi": 220,
                     "savefig.bbox": "tight", "mathtext.fontset": "cm"})
ZOOMS = {"adidas": ["2x", "5x"], "jockey": ["3x", "6x", "10x"]}
OUT: dict = {}


def final_preds(b):
    d = pd.concat([pd.read_csv(RES / b / "consensus_lopo_raghav_to_shashwat.csv"),
                   pd.read_csv(RES / b / "consensus_lopo_shashwat_to_raghav.csv")], ignore_index=True)
    d["pred"] = (d.p >= 0.5).astype(int)
    return d


def box(ax, x, y, w, h, title, sub, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.015", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.4, color=INK2, linespacing=1.2)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.1))


def architecture():
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.02, 0.96, "Offline: model building", fontsize=10.5, weight="bold", color=INK)
    ax.text(0.02, 0.46, "Online: local web application", fontsize=10.5, weight="bold", color=INK)
    w, h = 0.17, 0.2
    xs = [0.02, 0.215, 0.41, 0.605, 0.80]
    top = [("Photo capture", "Two phones,\nseveral zoom levels"), ("Data preparation", "De-duplication,\ntime-block split"),
           ("Multi-scale views", "Global, mid, fine,\nmicro crops"), ("Frozen encoders", "DINOv2-B and\nDINOv2-L features"),
           ("Classifier training", "Standardisation +\nlinear classifier")]
    bot = [("User upload", "Product, zoom level,\nphotographs"), ("Pre-processing", "Orientation, resize,\ngrayscale normalisation"),
           ("Multi-scale views", "Same crops as\nin training"), ("Saved model", "Encoders, statistics\nand classifier"),
           ("Verdict", "Real or Fake with\nprobability of fake")]
    cols = ["#e8f0fb", "#f1f1ef", "#f1f1ef", "#fbece5", "#fbece5"]
    edges = [REAL, INK2, INK2, FAKE, FAKE]
    for i, (t, s) in enumerate(top):
        box(ax, xs[i], 0.66, w, h, t, s, cols[i], edges[i])
        if i:
            arrow(ax, (xs[i - 1] + w + 0.002, 0.76), (xs[i] - 0.003, 0.76))
    bc = ["#e8f0fb", "#f1f1ef", "#f1f1ef", "#fbece5", "#e6f5ee"]
    be = [REAL, INK2, INK2, FAKE, GREEN]
    for i, (t, s) in enumerate(bot):
        box(ax, xs[i], 0.16, w, h, t, s, bc[i], be[i])
        if i:
            arrow(ax, (xs[i - 1] + w + 0.002, 0.26), (xs[i] - 0.003, 0.26))
    arrow(ax, (xs[4] + w / 2, 0.655), (xs[3] + w / 2 + 0.02, 0.365))
    ax.text(0.905, 0.50, "trained model\nsaved to disk", fontsize=7.6, color=INK2, ha="center", style="italic")
    fig.savefig(A / "architecture.png")
    plt.close(fig)


def sample_paths():
    m = pd.read_csv(ROOT / "data" / "manifest_fakeprod.csv") if (ROOT / "data" / "manifest_fakeprod.csv").exists() else None
    d = final_preds("adidas")
    j = final_preds("jockey")
    return d, j, m


def preprocess_and_crops():
    d = final_preds("adidas")
    r = d[(d.label == "real") & (d.zoom == "5x") & (d.person == "raghav")].sort_values("id").iloc[3]
    img = load_cached(ROOT / r.cache)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for ax, v, t in zip(axs, ("raw", "norm", "gray"), ("Original photograph", "Colour-normalised", "Grayscale-normalised")):
        ax.imshow(apply_variant(img, v)); ax.set_title(t, fontsize=9.5, color=INK); ax.axis("off")
    fig.savefig(A / "preprocess.png"); plt.close(fig)

    j = final_preds("jockey")
    r = j[(j.label == "fake") & (j.zoom == "6x")].sort_values("id").iloc[5]
    img = load_cached(ROOT / r.cache)
    w, h = img.size
    fig = plt.figure(figsize=(7.4, 4.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[2.2, 1], hspace=0.25, wspace=0.08)
    ax = fig.add_subplot(gs[0, :]); ax.imshow(img); ax.axis("off")
    colors = {"global": INK, "mid": REAL, "fine": FAKE, "micro": GREEN}
    examples = {}
    for name, frac, k in SCALES:
        bs = crop_boxes(w, h, frac, k)
        examples[name] = bs[len(bs) // 2]
        for (x0, y0, x1, y1) in bs:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=colors[name], lw=1.4 if name == "global" else 0.9))
    ax.set_title("Crop grid on a 2048-pixel photograph (black: global, blue: mid, orange: fine, green: micro)", fontsize=9, color=INK)
    for i, (name, frac, k) in enumerate(SCALES):
        a2 = fig.add_subplot(gs[1, i]); a2.imshow(img.crop(examples[name]).resize((224, 224))); a2.axis("off")
        a2.set_title(f"{name} ({k} crop{'s' if k > 1 else ''})", fontsize=8.5, color=colors[name])
    fig.savefig(A / "crops.png"); plt.close(fig)


def dataset_counts():
    c = pd.read_csv(RES / "dataset_analysis" / "dataset_counts.csv")
    g = c.groupby(["brand", "zoom"])[["real_unique", "fake_unique"]].sum()
    OUT["counts"] = {f"{b}_{z}": {"real": int(r.real_unique), "fake": int(r.fake_unique)} for (b, z), r in g.iterrows()}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [2, 3]})
    for ax, b in zip(axs, ("adidas", "jockey")):
        zs = ZOOMS[b]; x = np.arange(len(zs))
        for k, (lab, col) in enumerate((("real", REAL), ("fake", FAKE))):
            v = [OUT["counts"][f"{b}_{z}"][lab] for z in zs]
            ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=col, label=lab.capitalize(), edgecolor="white")
            for xi, vi in zip(x, v):
                ax.text(xi + (k - 0.5) * 0.36, vi, f"{vi}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x, [f"{z} zoom" for z in zs]); ax.set_title(b.capitalize(), fontsize=10, color=INK)
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    axs[0].set_ylabel("Photographs"); axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(A / "dataset_counts.png"); plt.close(fig)


def encoders_and_reg():
    names = {"clip_b16__raw": "CLIP ViT-B/16", "convnext_t__norm": "ConvNeXt-Tiny", "convnext_t_ms__raw": "ConvNeXt-Tiny (multi-stage)",
             "dinov2_s__raw": "DINOv2-S", "dinov2_b__raw": "DINOv2-B", "dinov2_l__raw": "DINOv2-L",
             "dinov2_b__gray": "DINOv2-B (grayscale)", "dinov2_l__gray": "DINOv2-L (grayscale)"}
    enc, reg = {}, {}
    for b in ("adidas", "jockey"):
        w = pd.read_csv(RES / b / "lopo_wide.csv")
        base = w[(w.view == "gl") & (w.dom == "phone_zoom") & (w.capinv == 0) & (w.pca == 0)]
        for f, n in names.items():
            enc.setdefault(n, {})[b] = 100 * base[(base.feat == f) & (base.C == 1.0)]["mean"].mean()
        for C in sorted(base.C.unique()):
            reg.setdefault(f"{C:g}", {})[b] = 100 * base[base.feat.isin(["dinov2_b__gray", "dinov2_l__gray"]) & (base.C == C)]["mean"].mean()
    OUT["encoders"], OUT["reg"] = enc, reg
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    labs = list(names.values()); x = np.arange(len(labs))
    for k, (b, col) in enumerate((("adidas", REAL), ("jockey", FAKE))):
        v = [enc[n][b] for n in labs]
        ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=b.capitalize(), edgecolor="white")
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 0.5) * 0.38, vi + 0.6, f"{vi:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, [l.replace(" (", "\n(").replace("ConvNeXt-Tiny", "ConvNeXt-T").replace("CLIP ", "CLIP\n") for l in labs],
                  fontsize=7.4)
    ax.set_ylim(40, 85); ax.set_ylabel("Balanced accuracy (%)")
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.savefig(A / "encoders.png"); plt.close(fig)


def ft_curves():
    runs = [("adidas", "deit_s", "Adidas: DeiT-Small"), ("adidas", "convnext_t", "Adidas: ConvNeXt-Tiny"),
            ("jockey", "vit_s16", "Jockey: ViT-Small/16"), ("jockey", "convnext_t", "Jockey: ConvNeXt-Tiny")]
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.4), sharey=False)
    OUT["ft_epochs"] = {}
    for ax, (b, a, t) in zip(axs, runs):
        h = pd.read_csv(RES / b / "finetune" / f"hist__{a}_224_raw_both_all_bce_s0.csv")
        ax.plot(h.epoch + 1, h.train_loss, color=REAL, lw=1.3, label="Training loss")
        ax.plot(h.epoch + 1, h.val_loss, color=FAKE, lw=1.3, label="Validation loss")
        a2 = ax.twinx(); a2.plot(h.epoch + 1, 100 * h.val_bal_acc, color=GREEN, lw=1.2, ls="--", label="Validation bal. acc.")
        a2.set_ylim(50, 101); a2.tick_params(labelsize=7, colors=INK2); a2.spines["top"].set_visible(False)
        ax.set_title(t, fontsize=8.5, color=INK); ax.set_xlabel("Epoch", fontsize=8); ax.tick_params(labelsize=7)
        OUT["ft_epochs"][t] = int(len(h))
    axs[0].set_ylabel("Loss", fontsize=8)
    l1, n1 = axs[0].get_legend_handles_labels()
    fig.legend(l1 + [plt.Line2D([], [], color=GREEN, ls="--")], n1 + ["Validation balanced accuracy (right axis)"],
               loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(A / "ft_curves.png"); plt.close(fig)


def metrics_tables():
    met = {}
    for b in ("adidas", "jockey"):
        d = final_preds(b)
        rows = {}
        for z in ZOOMS[b] + ["all"]:
            s = d if z == "all" else d[d.zoom == z]
            tp = int(((s.y == 1) & (s.pred == 1)).sum()); tn = int(((s.y == 0) & (s.pred == 0)).sum())
            fp = int(((s.y == 0) & (s.pred == 1)).sum()); fn = int(((s.y == 1) & (s.pred == 0)).sum())
            rec = tp / (tp + fn); spec = tn / (tn + fp); prec = tp / (tp + fp) if tp + fp else float("nan")
            rows[z] = dict(n=len(s), tp=tp, tn=tn, fp=fp, fn=fn, acc=100 * (tp + tn) / len(s), bal=100 * (rec + spec) / 2,
                           prec=100 * prec, rec=100 * rec, spec=100 * spec, f1=100 * 2 * prec * rec / (prec + rec),
                           auc=roc_auc_score(s.y, s.p))
        met[b] = rows
    OUT["metrics"] = met

    fig, axs = plt.subplots(1, 5, figsize=(8.4, 2.0), gridspec_kw={"wspace": 0.35})
    for ax, (b, z) in zip(axs, [("adidas", z) for z in ZOOMS["adidas"]] + [("jockey", z) for z in ZOOMS["jockey"]]):
        r = met[b][z]; m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(m / m.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for k in range(2):
                v = m[i, k] / m[i].sum()
                ax.text(k, i, f"{m[i, k]}\n({100 * v:.0f}%)", ha="center", va="center", fontsize=7.2, color="white" if v > 0.6 else INK)
        ax.set_xticks([0, 1], ["Real", "Fake"], fontsize=7); ax.set_yticks([0, 1], ["Real", "Fake"] if ax is axs[0] else ["", ""], fontsize=7)
        ax.set_title(f"{b.capitalize()} {z}", fontsize=8.5, color=INK)
        for s in ax.spines.values(): s.set_visible(False)
    axs[0].set_ylabel("True class", fontsize=7.5)
    fig.text(0.5, -0.04, "Predicted class", ha="center", fontsize=8, color=INK2)
    fig.savefig(A / "confusion.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1))
    pal = ["#2a78d6", "#eb6834", "#1b9e6e"]
    for ax, b in zip(axs, ("adidas", "jockey")):
        d = final_preds(b)
        for z, c in zip(ZOOMS[b], pal):
            s = d[d.zoom == z]; f, t, _ = roc_curve(s.y, s.p)
            ax.plot(f, t, color=c, lw=1.5, label=f"{z} zoom (AUC {met[b][z]['auc']:.2f})")
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls=":")
        ax.set_title(b.capitalize(), fontsize=10, color=INK); ax.set_xlabel("False positive rate", fontsize=8.5)
        ax.legend(frameon=False, fontsize=7.5, loc="lower right"); ax.set_aspect("equal")
    axs[0].set_ylabel("True positive rate", fontsize=8.5)
    fig.savefig(A / "roc.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, b in zip(axs, ("adidas", "jockey")):
        d = final_preds(b); bins = np.linspace(0, 1, 21)
        for lab, c in (("real", REAL), ("fake", FAKE)):
            ax.hist(d[d.label == lab].p, bins=bins, color=c, alpha=0.65, label=lab.capitalize(), edgecolor="white")
        ax.axvline(0.5, color=INK2, lw=0.9, ls="--")
        ax.set_title(b.capitalize(), fontsize=10, color=INK); ax.set_xlabel("Predicted probability of fake", fontsize=8.5)
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("Photographs", fontsize=8.5)
    fig.savefig(A / "probhist.png"); plt.close(fig)


def examples():
    for b in ("adidas", "jockey"):
        d = final_preds(b)
        d["ok"] = d.pred == d.y
        rows = []
        for lab in ("real", "fake"):
            for ok in (True, False):
                s = d[(d.label == lab) & (d.ok == ok)]
                if ok:
                    s = s.assign(c=np.where(s.y == 1, s.p, 1 - s.p)).sort_values("c", ascending=False)
                else:
                    s = s.assign(c=np.where(s.y == 1, 1 - s.p, s.p)).sort_values("c", ascending=False)
                pick = []
                for z in ZOOMS[b]:
                    t = s[s.zoom == z]
                    if len(t):
                        pick.append(t.iloc[0])
                while len(pick) < 4 and len(s) > len(pick):
                    pick.append(s.iloc[len(pick)])
                rows.append((lab, ok, pick[:4]))
        fig, axs = plt.subplots(4, 4, figsize=(7.2, 7.6))
        for i, (lab, ok, pick) in enumerate(rows):
            for k in range(4):
                ax = axs[i, k]; ax.axis("off")
                if k >= len(pick):
                    continue
                r = pick[k]; img = load_cached(ROOT / r.cache, 900); w, h = img.size; c = min(w, h)
                img = img.crop(((w - c) // 2, (h - c) // 2, (w + c) // 2, (h + c) // 2)).resize((300, 300))
                ax.imshow(img)
                col = REAL if lab == "real" else FAKE
                for s in ("left", "right", "top", "bottom"):
                    pass
                ax.add_patch(Rectangle((0, 0), 299, 299, fill=False, ec=col, lw=2.2))
                ax.set_title(f"{r.zoom}, P(fake) = {r.p:.2f}", fontsize=7.5, color=GREEN if ok else "#c0392b")
            axs[i, 0].text(-40, 150, f"{lab.capitalize()}\n{'correct' if ok else 'wrong'}", ha="right", va="center", fontsize=8.5,
                           color=INK, weight="bold")
        fig.savefig(A / f"examples_{b}.png"); plt.close(fig)


def robustness():
    names = {"clean": "Clean", "blur_s1": "Blur σ=1", "blur_s2": "Blur σ=2", "blur_s4": "Blur σ=4", "dark_0.6": "Dark ×0.6",
             "dark_0.4": "Dark ×0.4", "bright_1.4": "Bright ×1.4", "noise_8": "Noise σ=8", "noise_16": "Noise σ=16",
             "noise_32": "Noise σ=32", "jpeg_q30": "JPEG q30", "jpeg_q10": "JPEG q10", "lowres_0.5": "Half res.", "lowres_0.25": "Quarter res."}
    rob = {}
    fig, axs = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True, gridspec_kw={"hspace": 0.45})
    for ax, b in zip(axs, ("adidas", "jockey")):
        r = pd.read_csv(RES / b / "robustness.csv"); r = r[r.person == "both"]
        mods = list(r.model.unique())
        x = np.arange(len(names))
        for k, (m, col) in enumerate(zip(mods, (REAL, FAKE))):
            s = r[r.model == m].set_index("perturbation")
            v = [100 * s.loc[p, "bal_acc"] for p in names]
            lab = "Linear classifier on frozen DINOv2 features" if "probe" in m else "Fine-tuned " + ("DeiT-Small" if "deit" in m else "ViT-Small/16")
            ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=lab, edgecolor="white")
            rob.setdefault(b, {})[lab] = {names[p]: 100 * s.loc[p, "bal_acc"] for p in names}
        ax.set_ylim(60, 101); ax.set_ylabel("Bal. accuracy (%)", fontsize=8.5); ax.set_title(b.capitalize(), fontsize=10, color=INK, pad=22)
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2)
    axs[1].set_xticks(np.arange(len(names)), list(names.values()), rotation=40, ha="right", fontsize=7.5)
    fig.savefig(A / "robustness.png"); plt.close(fig)
    OUT["robust"] = rob
    OUT["robust_n"] = {b: int(pd.read_csv(RES / b / "robustness.csv").query("person=='both'").n.iloc[0]) for b in ("adidas", "jockey")}


def phase12():
    v2 = PROJ / "results" / "v2"
    r = json.load(open(v2 / "convnext_tiny_224" / "results.json"))
    OUT["p1_hyper"] = r["hyperparameters"]
    OUT["p1_conv"] = {"best_epoch": r["best_epoch"], "total_epochs": r["total_epochs"], "per_class": r["test_metrics"]["per_class"],
                      "cm": r["test_metrics"]["confusion_matrix"], "per_day": r["test_metrics"]["per_day"]}
    OUT["p1_models"] = {}
    for m in ("convnext_tiny_224", "convnext_tiny_384", "efficientnet_b3_300"):
        x = json.load(open(v2 / m / "results.json"))
        OUT["p1_models"][m] = {"size": x["image_size"], "best_epoch": x["best_epoch"], "epochs": x["total_epochs"],
                               "bs": x["hyperparameters"]["batch_size"], "acc": 100 * x["test_metrics"]["accuracy"],
                               "f1": 100 * x["test_metrics"]["f1"]}
    OUT["p1_glcm"] = json.load(open(v2 / "glcm" / "glcm_results.json"))
    rt = pd.read_csv(PROJ / "results" / "random_test_results" / "random_test_results.csv")
    OUT["p1_random"] = rt.to_dict(orient="records")
    shutil.copy(v2 / "convnext_tiny_224" / "training_curves.png", A / "p1_curves.png")
    shutil.copy(v2 / "convnext_tiny_224" / "confusion_matrix.png", A / "p1_confusion.png")
    rf = PROJ / "results" / "report_figures"
    for s, t in (("chartG_heatmap.png", "p2_heatmap.png"), ("chartD_overall.png", "p2_overall.png"), ("chartE_diff.png", "p2_diff.png"),
                 ("chart5_lighting_and_blur.png", "p2_light_blur.png")):
        shutil.copy(rf / s, A / t)
    # p2_illum.png is drawn by p2_illum_plot.py (same values as the Phase 2 study, without photo counts in the titles)
    shutil.copy(ROOT / "figures" / "adidas" / "gradcam_deit_s_both_test.png", A / "gradcam_adidas.png")
    shutil.copy(ROOT / "figures" / "jockey" / "gradcam_vit_s16_both_test.png", A / "gradcam_jockey.png")


if __name__ == "__main__":
    architecture()
    preprocess_and_crops()
    dataset_counts()
    encoders_and_reg()
    ft_curves()
    metrics_tables()
    examples()
    robustness()
    phase12()
    json.dump(OUT, open(A / "ext.json", "w"), indent=1, default=float)
    print(json.dumps({k: OUT[k] for k in ("counts", "encoders", "reg", "metrics", "robust_n", "ft_epochs")}, indent=1, default=float))
