"""Multi-zoom fusion: classify an item from one photograph at EACH zoom level.

No per-item IDs exist (each person x class is treated as one item), so an 'item observation' is a
tuple with one image per zoom drawn from the same person and class, and - crucially - from the same
split (dev tuples from dev blocks, test tuples from test blocks, external tuples from the other
person's data). Tuples are sampled with a fixed seed.
  late fusion  : per-zoom probes (trained on that zoom's dev images) -> mean of probabilities
  early fusion : probe trained on concatenated tuple features (dev tuples) -> applied to test tuples
  single-zoom  : the same per-zoom probes on the tuple members, for comparison
Output: results/<brand>/multizoom.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import RESULTS, ZOOMS
from .metrics import binary_metrics
from .probe import fit_ridge_select, get_X, strat_key, subset


def sample_tuples(d, zooms, n_per_class, rng):
    out = []
    for y in (0, 1):
        pools = [d[(d.y == y) & (d.zoom == z)].id.values for z in zooms]
        if any(len(p) == 0 for p in pools):
            continue
        for _ in range(n_per_class):
            out.append([rng.choice(p) for p in pools] + [y])
    return pd.DataFrame(out, columns=list(zooms) + ["y"])


def run(feat, view, brand, person, n=500, seed=0):
    zooms = ZOOMS[brand]
    rng = np.random.default_rng(seed)
    dev = subset(person, brand, "dev")
    test = subset(person, brand, "test")
    other = "shashwat" if person == "raghav" else "raghav"
    ext = subset(other, brand, None)
    rows = []
    # per-zoom probes
    probes = {}
    for z in zooms:
        dz = dev[dev.zoom == z].reset_index(drop=True)
        X = get_X(feat, view, dz.id.values)
        probes[z], _ = fit_ridge_select(X, dz.y.values, dz.group.values, strat_key(dz), seed)
    # early-fusion probe on dev tuples
    dev_t = sample_tuples(dev, zooms, n, rng)
    Xdev = np.concatenate([get_X(feat, view, dev_t[z].values) for z in zooms], 1)
    grp = dev.set_index("id").group
    g_dev = dev_t[zooms[0]].map(grp).values  # group of first member (blocks keep CV honest enough for C choice)
    early, _ = fit_ridge_select(Xdev, dev_t.y.values, g_dev, dev_t.y.astype(str).values, seed)
    for which, d in [("test", test), ("external", ext)]:
        T = sample_tuples(d, zooms, n, rng)
        P = {z: probes[z].predict_proba(get_X(feat, view, T[z].values)) for z in zooms}
        for z in zooms:
            rows.append({"eval": which, "method": f"single {z}", **binary_metrics(T.y, P[z])})
        rows.append({"eval": which, "method": "late fusion (mean)", **binary_metrics(T.y, np.mean([P[z] for z in zooms], 0))})
        Xt = np.concatenate([get_X(feat, view, T[z].values) for z in zooms], 1)
        rows.append({"eval": which, "method": "early fusion (concat)", **binary_metrics(T.y, early.predict_proba(Xt))})
    df = pd.DataFrame(rows)
    df.insert(0, "person", person)
    df.insert(0, "feat", f"{feat}:{view}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", required=True)
    ap.add_argument("--feats", required=True, help="feat:view,feat:view")
    a = ap.parse_args()
    out = []
    for fv in a.feats.split(","):
        f, v = fv.split(":")
        for p in ("raghav", "shashwat"):
            d = run(f, v, a.brand, p)
            print(d[["feat", "person", "eval", "method", "bal_acc", "auc"]].round(3).to_string(index=False), flush=True)
            out.append(d)
    pd.concat(out).to_csv(RESULTS / a.brand / "multizoom.csv", index=False)


if __name__ == "__main__":
    main()
