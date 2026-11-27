"""Collect fine-tuning runs into one table per brand: results/<brand>/finetune_summary.csv
Columns: run config, best inner-val balanced accuracy (selection signal), held-out test and external
metrics (with and without TTA), per-zoom test balanced accuracy, latency, params, train time, and CV
(out-of-fold) metrics when a --cv run exists for the same configuration.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .common import RESULTS, ZOOMS
from .metrics import binary_metrics, group_bootstrap_ci


def collect(brand):
    d = RESULTS / brand / "finetune"
    rows = []
    for cf in sorted(d.glob("cfg__*.json")):
        name = cf.name[5:-5]
        cfg = json.load(open(cf))
        pr = pd.read_csv(d / f"preds__{name}.csv")
        hist = pd.read_csv(d / f"hist__{name}.csv")
        best = hist.iloc[int(np.argmax(hist.val_bal_acc - 0.01 * hist.val_loss))]
        r = {"name": name, "arch": cfg["arch"], "size": cfg["size"], "variant": cfg["variant"], "person": cfg["person"],
             "seed": cfg["seed"], "loss": cfg["loss"], "zooms": cfg["zooms"], "val_bal_acc": best.val_bal_acc,
             "best_epoch": int(best.epoch), "epochs_run": len(hist), "latency_ms": cfg["latency_ms"],
             "params_M": cfg["params_M"], "train_secs": cfg["train_secs"]}
        for ev, pre in (("test", "test"), ("external", "ext")):
            e = pr[pr["eval"] == ev]
            if not len(e):
                continue
            m, mt = binary_metrics(e.y, e.p), binary_metrics(e.y, e.p_tta)
            for k in ("acc", "bal_acc", "f1", "auc", "precision", "recall"):
                r[f"{pre}_{k}"] = m[k]
            r[f"{pre}_bal_acc_tta"] = mt["bal_acc"]
            r[f"{pre}_bal_acc_lo"], r[f"{pre}_bal_acc_hi"] = group_bootstrap_ci(e.y, e.p, e.group, n_boot=300)
            for z in ZOOMS[brand]:
                ez = e[e.zoom == z]
                if len(ez) and ez.y.nunique() > 1:
                    r[f"{pre}_bal_acc_{z}"] = binary_metrics(ez.y, ez.p)["bal_acc"]
        cvf = d / f"cv__{name}.csv"
        if cvf.exists():
            c = pd.read_csv(cvf)
            r["cv_bal_acc"] = binary_metrics(c.y, c.p)["bal_acc"]
            r["cv_auc"] = binary_metrics(c.y, c.p)["auc"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / brand / "finetune_summary.csv", index=False)
    return df


if __name__ == "__main__":
    for b in sys.argv[1:] or ["adidas", "jockey"]:
        df = collect(b)
        if len(df):
            print(df[["arch", "person", "variant", "val_bal_acc", "test_bal_acc", "ext_bal_acc", "ext_bal_acc_tta",
                      "latency_ms"]].round(3).to_string(index=False))
