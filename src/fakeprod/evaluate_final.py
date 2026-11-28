"""Final real-vs-fake evaluation from the saved predictions of the final model.

The final model (DINOv2-B + DINOv2-L, grayscale-normalised input, global + local views, per camera x zoom
standardisation, ridge classifier) is trained on the photographs of one phone and tested on all photographs of the
other phone, in both directions. This script recomputes, from those saved predictions, the accuracy for each class and
zoom level and the summary metrics reported in Chapter 6 of the report.

    python -m src.fakeprod.evaluate_final --brand adidas
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import RESULTS, ZOOMS


def load(brand: str) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(RESULTS / brand / f"consensus_lopo_{x}.csv", usecols=["label", "y", "zoom", "p"])
                   for x in ("raghav_to_shashwat", "shashwat_to_raghav")], ignore_index=True)
    d["pred"] = (d.p >= 0.5).astype(int)
    return d


def table(brand: str) -> pd.DataFrame:
    d = load(brand)
    rows = []
    for z in ZOOMS[brand] + ["all"]:
        s = d if z == "all" else d[d.zoom == z]
        real = (s[s.y == 0].pred == 0).mean()
        fake = (s[s.y == 1].pred == 1).mean()
        tp = int(((s.y == 1) & (s.pred == 1)).sum()); fp = int(((s.y == 0) & (s.pred == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rows.append({"zoom": z, "photos": len(s), "real_acc": 100 * real, "fake_acc": 100 * fake,
                     "accuracy": 100 * (s.pred == s.y).mean(), "balanced_acc": 50 * (real + fake),
                     "precision": 100 * prec, "f1": 100 * 2 * prec * fake / (prec + fake), "auc": roc_auc_score(s.y, s.p)})
    return pd.DataFrame(rows).set_index("zoom")


def main(brand: str | None = None):
    if brand is None:
        ap = argparse.ArgumentParser()
        ap.add_argument("--brand", required=True, choices=list(ZOOMS))
        brand = ap.parse_args().brand
    t = table(brand)
    print(f"{brand.capitalize()}: final model on photographs from a phone not used for training\n")
    print(t.round({"real_acc": 1, "fake_acc": 1, "accuracy": 1, "balanced_acc": 1, "precision": 1, "f1": 1, "auc": 3})
          .to_string())
    return t


if __name__ == "__main__":
    main()
