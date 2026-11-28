"""Consensus de-overfitted recipe (one recipe for both products, no per-brand tuning).

Derived from the AVERAGE paired effect of each lever over all LOPO configurations of both brands (robust to the
winner's curse of picking a maximum): per-phone x zoom standardisation (+0.07 / +0.11 on average), grayscale-
normalised input, global+local multi-scale view, DINOv2 encoders; no capture projection / PCA (they did not help);
default C = 1. To avoid choosing between DINOv2-B and DINOv2-L (tied on average), their probabilities are averaged.

Reports, per brand: leave-one-phone-out (both directions, per zoom) and seen-phone held-out test (train on both
phones' dev blocks, test on their test blocks). Saves the deploy ensemble to models/deploy/<brand>_<enc>.npz.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from .antioverfit import dom_standardise, keys_of, t
from .common import MODELS, RESULTS, ZOOMS
from .features import BACKBONES
from .metrics import binary_metrics, group_bootstrap_ci
from .probe import RidgePath, splits, view_matrix

RECIPE = {"variant": "gray", "view": "gl", "dom": "phone_zoom", "C": 1.0, "encoders": ["dinov2_b", "dinov2_l"]}


def fit_predict(dtr, dte, enc):
    feat = f"{enc}__{RECIPE['variant']}"
    Xtr = dom_standardise(t(view_matrix(feat, RECIPE["view"], dtr.id.values)), keys_of(dtr)[RECIPE["dom"]])
    Xte = dom_standardise(t(view_matrix(feat, RECIPE["view"], dte.id.values)), keys_of(dte)[RECIPE["dom"]])
    m = RidgePath().fit(Xtr, t(dtr.y.values)).set_c(RECIPE["C"])
    return m.predict_proba(Xte), m


def metrics_block(d, p):
    m = binary_metrics(d.y, p)
    lo, hi = group_bootstrap_ci(d.y, p, d.group, n_boot=500)
    out = {"n": m["n"], "acc": m["acc"], "bal_acc": m["bal_acc"], "auc": m["auc"], "bal_acc_ci": [lo, hi],
           "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"]}
    for z in d.zoom.unique():
        mz = (d.zoom == z).values
        out[f"acc_{z}"] = binary_metrics(d.y[mz], p[mz])["acc"]
        out[f"bal_acc_{z}"] = binary_metrics(d.y[mz], p[mz])["bal_acc"]
    return out


def main():
    allsp = splits()
    res = {"recipe": RECIPE}
    for brand in ("adidas", "jockey"):
        d = allsp[allsp.brand == brand].reset_index(drop=True)
        R = {}
        # leave-one-phone-out
        for src, tgt, lab in (("raghav", "shashwat", "R->S"), ("shashwat", "raghav", "S->R")):
            dtr, dte = d[d.person == src].reset_index(drop=True), d[d.person == tgt].reset_index(drop=True)
            ps = {enc: fit_predict(dtr, dte, enc)[0] for enc in RECIPE["encoders"]}
            R[f"lopo_{lab}"] = {**{enc: metrics_block(dte, p)["bal_acc"] for enc, p in ps.items()},
                                "ensemble": metrics_block(dte, np.mean(list(ps.values()), 0))}
            dte.assign(p=np.mean(list(ps.values()), 0)).to_csv(RESULTS / brand / f"consensus_lopo_{src}_to_{tgt}.csv", index=False)
        R["lopo_mean_bal_acc"] = float(np.mean([R["lopo_R->S"]["ensemble"]["bal_acc"], R["lopo_S->R"]["ensemble"]["bal_acc"]]))
        R["lopo_mean_acc"] = float(np.mean([R["lopo_R->S"]["ensemble"]["acc"], R["lopo_S->R"]["ensemble"]["acc"]]))
        # seen phones: dev blocks of both -> test blocks of both
        dev, test = d[d.split == "dev"].reset_index(drop=True), d[d.split == "test"].reset_index(drop=True)
        ps = [fit_predict(dev, test, enc)[0] for enc in RECIPE["encoders"]]
        R["seen_phone_test"] = metrics_block(test, np.mean(ps, 0))
        test.assign(p=np.mean(ps, 0)).to_csv(RESULTS / brand / "consensus_seen_test.csv", index=False)
        # deploy: fit on ALL photographs of both phones, save per encoder
        (MODELS / "deploy").mkdir(parents=True, exist_ok=True)
        for enc in RECIPE["encoders"]:
            feat = f"{enc}__{RECIPE['variant']}"
            X = t(view_matrix(feat, RECIPE["view"], d.id.values))
            k = keys_of(d)[RECIPE["dom"]]
            stats = {}
            for g in np.unique(k):
                mm = torch.as_tensor(k == g)
                stats[f"dmu__{g}"] = X[mm].mean(0).cpu().numpy()
                stats[f"dsd__{g}"] = (X[mm].std(0) + 1e-6).cpu().numpy()
            m = RidgePath().fit(dom_standardise(X, k), t(d.y.values)).set_c(RECIPE["C"])
            meta = {"brand": brand, "backbone": enc, "timm_id": BACKBONES[enc][0], "multistage": False,
                    "variant": RECIPE["variant"], "view": RECIPE["view"], "dom": RECIPE["dom"], "capinv": 0, "pca": 0,
                    "C": RECIPE["C"], "zooms": ZOOMS[brand]}
            np.savez(MODELS / "deploy" / f"{brand}_{enc}.npz", meta=json.dumps(meta), w=m.w_.cpu().numpy(),
                     tm=np.array(float(m.tm)), mu_x=m.mu_x.cpu().numpy(), sd=m.sd.cpu().numpy(), zm=m.zm.cpu().numpy(),
                     **stats)
        res[brand] = R
        e1, e2 = R["lopo_R->S"]["ensemble"], R["lopo_S->R"]["ensemble"]
        print(f"{brand}: UNSEEN PHONE  R->S bal.acc {e1['bal_acc']:.3f} (acc {e1['acc']:.3f}, AUC {e1['auc']:.3f}) | "
              f"S->R {e2['bal_acc']:.3f} (acc {e2['acc']:.3f}, AUC {e2['auc']:.3f}) | mean {R['lopo_mean_bal_acc']:.3f}\n"
              f"        per-encoder R->S {[round(R['lopo_R->S'][e], 3) for e in RECIPE['encoders']]}, "
              f"S->R {[round(R['lopo_S->R'][e], 3) for e in RECIPE['encoders']]}\n"
              f"        SEEN PHONES (held-out blocks) acc {R['seen_phone_test']['acc']:.3f}, "
              f"bal.acc {R['seen_phone_test']['bal_acc']:.3f}", flush=True)
        for lab in ("R->S", "S->R"):
            print("        per zoom", lab, {z: round(R[f"lopo_{lab}"]["ensemble"][f"bal_acc_{z}"], 3) for z in ZOOMS[brand]})
    json.dump(res, open(RESULTS / "consensus_summary.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
