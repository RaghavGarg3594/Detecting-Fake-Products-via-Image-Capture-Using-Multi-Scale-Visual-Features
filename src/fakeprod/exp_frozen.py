"""Driver for all frozen-feature experiments (Phase 1 = adidas, Phase 2 = jockey).

  python -m src.fakeprod.exp_frozen --brand adidas --stage screen
  stages: screen | scales | heads | variants | zoom | combined
Every row written to results/<brand>/frozen_<stage>.csv contains the config and
cv_* (mean over seeds, std over seeds, cluster-bootstrap CI of seed 0), test_* and ext_* metrics.
Predictions are saved to results/<brand>/preds/ for the independent re-evaluation and figures.
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from .common import RESULTS, SEEDS, ZOOMS
from .metrics import binary_metrics, group_bootstrap_ci
from .probe import run_cv, run_holdout

KEYS = ("acc", "bal_acc", "f1", "auc", "precision", "recall")


def summarize_cv(oof: pd.DataFrame, prefix="cv"):
    per_seed = [binary_metrics(d.y, d.p) for _, d in oof.groupby("seed")]
    out = {}
    for k in KEYS:
        v = np.array([m[k] for m in per_seed])
        out[f"{prefix}_{k}"] = v.mean()
        out[f"{prefix}_{k}_std"] = v.std(ddof=1) if len(v) > 1 else 0.0
    s0 = oof[oof.seed == oof.seed.min()]
    out[f"{prefix}_bal_acc_lo"], out[f"{prefix}_bal_acc_hi"] = group_bootstrap_ci(s0.y, s0.p, s0.group, n_boot=300)
    return out


def summarize_eval(pred: pd.DataFrame, which: str, prefix: str, ci=True):
    d = pred[pred["eval"] == which]
    if not len(d):
        return {}
    m = binary_metrics(d.y, d.p)
    out = {f"{prefix}_{k}": m[k] for k in KEYS + ("n", "tn", "fp", "fn", "tp")}
    if ci:
        out[f"{prefix}_bal_acc_lo"], out[f"{prefix}_bal_acc_hi"] = group_bootstrap_ci(d.y, d.p, d.group, n_boot=300)
    return out


def run_config(brand, feat, view, person, head="ridge", seeds=SEEDS, train_zooms=None, test_zooms=None,
               do_cv=True, tag="", target_norm=False):
    t0 = time.time()
    row = dict(brand=brand, feat=feat, view=view, person=person if isinstance(person, str) else "+".join(person),
               head=head, train_zooms=",".join(train_zooms) if train_zooms else "all",
               test_zooms=",".join(test_zooms) if test_zooms else "all", tag=tag)
    pdir = RESULTS / brand / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    name = f"{feat}__{view}__{row['person']}__{head}__{row['train_zooms']}__{row['test_zooms']}".replace(",", "-")
    if target_norm:
        name += "__da"
    if do_cv:
        oof = run_cv(feat, view, person, brand, head, seeds, zooms=train_zooms)
        row.update(summarize_cv(oof))
        oof.to_csv(pdir / f"cv__{name}.csv", index=False)
    pred, lam, _ = run_holdout(feat, view, person, brand, head, seed=0, train_zooms=train_zooms, test_zooms=test_zooms,
                               target_norm=target_norm)
    pred.to_csv(pdir / f"holdout__{name}.csv", index=False)
    row["reg"] = lam
    row.update(summarize_eval(pred, "test", "test"))
    row.update(summarize_eval(pred, "external", "ext"))
    # per-zoom breakdown of the held-out test
    for z in ZOOMS[brand]:
        dz = pred[(pred["eval"] == "test") & (pred.zoom == z)]
        if len(dz) and dz.y.nunique() > 1:
            row[f"test_bal_acc_{z}"] = binary_metrics(dz.y, dz.p)["bal_acc"]
        dz = pred[(pred["eval"] == "external") & (pred.zoom == z)]
        if len(dz) and dz.y.nunique() > 1:
            row[f"ext_bal_acc_{z}"] = binary_metrics(dz.y, dz.p)["bal_acc"]
    row["secs"] = time.time() - t0
    return row


def append(rows, path):
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def log(row):
    print(f"{row['person']:>16} {row['feat']:>28} {row['view']:>9} {row['head']:>4} "
          f"cv={row.get('cv_bal_acc', float('nan')):.3f}±{row.get('cv_bal_acc_std', 0):.3f} "
          f"test={row.get('test_bal_acc', float('nan')):.3f} ext={row.get('ext_bal_acc', float('nan')):.3f} "
          f"({row['secs']:.0f}s)", flush=True)


BACKBONES = ["dinov2_s", "dinov2_b", "dinov2_l", "clip_b16", "vit_b16", "deit_s", "swin_t", "convnext_t",
             "convnext_t_ms", "resnet50", "effnet_b0", "effnetv2_s", "densenet121", "mobilenetv3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--feats", default="")
    ap.add_argument("--variant", default="raw")
    a = ap.parse_args()
    out = RESULTS / a.brand / f"frozen_{a.stage}.csv"
    persons = ["raghav", "shashwat"]
    rows = []

    def go(**kw):
        r = run_config(a.brand, **kw)
        log(r)
        rows.append(r)

    if a.stage == "screen":
        feats = a.feats.split(",") if a.feats else BACKBONES
        for f, v, p in itertools.product(feats, ["global", "ms"], persons):
            go(feat=f"{f}__{a.variant}", view=v, person=p)
    elif a.stage == "scales":
        for f, p in itertools.product(a.feats.split(","), persons):
            for v in ["global", "mid", "fine", "micro", "local", "gm", "gl", "ms", "all", "vote_fine", "vote_micro"]:
                go(feat=f, view=v, person=p)
        for p in persons:
            go(feat="handcrafted__norm", view="global", person=p, tag="hc_global")
            go(feat="handcrafted__norm", view="ms", person=p, tag="hc_2scale")
            for f in a.feats.split(","):
                go(feat=f"{f}+handcrafted__norm", view="ms", person=p, tag="deep+hc")
    elif a.stage == "heads":
        for f, p, h in itertools.product(a.feats.split(","), persons, ["ridge", "lr", "svm", "xgb"]):
            fv, v = f.split(":")
            go(feat=fv, view=v, person=p, head=h)
    elif a.stage == "variants":
        for f, p, var in itertools.product(a.feats.split(","), persons, ["raw", "norm", "gray"]):
            fv, v = f.split(":")
            go(feat=fv.replace("__raw", f"__{var}"), view=v, person=p, tag=var)
    elif a.stage == "zoom":
        for f in a.feats.split(","):
            fv, v = f.split(":")
            for p in persons:
                for ztr, zte in itertools.product(ZOOMS[a.brand], ZOOMS[a.brand]):
                    go(feat=fv, view=v, person=p, train_zooms=[ztr], test_zooms=[zte], do_cv=(ztr == zte),
                       tag="cross_zoom")
    elif a.stage == "da":
        # unsupervised target-domain standardisation (no target labels) vs. plain transfer
        for f, p in itertools.product(a.feats.split(","), persons):
            fv, v = f.split(":")
            go(feat=fv, view=v, person=p, do_cv=False, tag="da", target_norm=True)
    elif a.stage == "capture":
        capture_baseline(a.brand)
        return
    elif a.stage == "combinedcv":
        # train on BOTH persons' development data; grouped CV on the pooled dev set; test on both held-out test sets
        for f in a.feats.split(","):
            fv, v = f.split(":")
            go(feat=fv, view=v, person=persons, do_cv=True, tag="combined_cv")
    elif a.stage == "combined":
        for f in a.feats.split(","):
            fv, v = f.split(":")
            go(feat=fv, view=v, person=persons, do_cv=False, tag="combined")
    append(rows, out)
    print("wrote", out)


def capture_baseline(brand):
    rows = []
    for f, h, p in itertools.product(["capture_stats", "capture_exif", "capture_all"], ["ridge", "xgb"], ["raghav", "shashwat"]):
        r = run_config(brand, feat=f, view="global", person=p, head=h, tag="capture_only")
        log(r)
        rows.append(r)
    append(rows, RESULTS / brand / "capture_baseline.csv")


if __name__ == "__main__":
    main()
