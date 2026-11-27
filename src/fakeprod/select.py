"""Model selection WITHOUT the held-out test set.

score = mean over the two persons of ( 0.5 * dev-CV balanced accuracy + 0.5 * external balanced accuracy )
The held-out test columns are deliberately ignored here.
  python -m src.fakeprod.select --csv results/adidas/frozen_screen.csv --top 5
"""
from __future__ import annotations

import argparse

import pandas as pd


def rank(df, keys=("feat", "view", "head", "tag")):
    keys = [k for k in keys if k in df.columns]
    d = df.copy()
    for k in keys:
        d[k] = d[k].fillna("")
    d["sel"] = 0.5 * d.cv_bal_acc + 0.5 * d.ext_bal_acc
    g = d.groupby(keys).agg(cv=("cv_bal_acc", "mean"), ext=("ext_bal_acc", "mean"), sel=("sel", "mean"),
                            n=("person", "nunique"), test=("test_bal_acc", "mean")).reset_index()
    g = g[g.n == 2].sort_values("sel", ascending=False)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    g = rank(pd.read_csv(a.csv))
    print(g.drop(columns=["test"]).head(a.top).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
