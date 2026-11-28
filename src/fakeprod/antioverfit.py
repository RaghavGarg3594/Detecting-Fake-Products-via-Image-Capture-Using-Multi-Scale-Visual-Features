"""Reducing overfitting to the capture session / phone, measured by LEAVE-ONE-PHONE-OUT (LOPO) evaluation.

Why: each class was photographed in one session per person, so within-dataset tests (even on held-out time
blocks) reward recognising the session, the sock and the lighting. The honest question is: how accurate is the
model on photographs from a phone/session it has never seen?  LOPO = train on all of one person's photographs
(one phone), test on all of the other person's photographs (other phone), both directions.

Anti-overfitting levers (all on frozen multi-scale embeddings, ridge head):
  * input variant   : raw / photometrically normalised / normalised grayscale
  * view            : global, global+local, 4-scale concat, all-crop mean, local-only (fine+micro, drops background)
  * domain std.     : none | per phone | per phone x zoom  (unsupervised: uses unlabelled images of that phone only)
  * capture-invariant projection (capinv): remove the feature subspace that linearly predicts the 13 capture
                      statistics (brightness, contrast, sharpness, noise, colour, background) - iterated twice
  * PCA             : none | 128 components
  * L2 strength     : C in {1e-2, 1e-1, 1, 10, 100} x mean eigenvalue

Honest selection (cross-fitting): the number reported for direction R->S uses the configuration that was best for
the OTHER direction S->R (and vice versa), so the test phone's labels are never used to choose anything.
Output: results/<brand>/lopo_grid.csv, results/lopo_summary.json
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd
import torch

from .common import RESULTS, ZOOMS
from .metrics import binary_metrics
from .probe import DEV, RidgePath, splits, view_matrix

STATS = ["brightness", "contrast_rms", "sharpness_lapvar", "sharpness_tenengrad", "noise_sigma", "cct_approx",
         "rb_ratio", "saturation", "border_brightness", "border_std", "centre_border_diff", "frac_clipped_high",
         "frac_clipped_low"]
FEATS = ["dinov2_l__raw", "dinov2_l__norm", "dinov2_l__gray", "dinov2_b__raw", "dinov2_b__norm", "dinov2_b__gray",
         "dinov2_s__raw", "dinov2_s__norm", "clip_b16__raw", "convnext_t_ms__raw", "convnext_t__norm"]
VIEWS = ["global", "gl", "ms", "all", "local"]
DOMS = ["none", "phone", "phone_zoom"]
CAPINV = [0, 1]
PCA = [0, 128]
CS = [1e-2, 1e-1, 1.0, 10.0, 100.0]


def t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)


def dom_standardise(X, keys):
    """Standardise features within each group (phone, or phone x zoom). Unsupervised: no labels used."""
    X = X.clone()
    for k in np.unique(keys):
        m = torch.as_tensor(keys == k, device=DEV)
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-6
        X[m] = (X[m] - mu) / sd
    return X


def capinv_fit(X, C, iters=2, lam=1.0):
    """Iterative null-space projection: directions of X that predict capture statistics C are removed."""
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Cs = (C - C.mean(0)) / (C.std(0) + 1e-6)
    P = torch.eye(X.shape[1], device=DEV)
    for _ in range(iters):
        Z = Xs @ P
        # ridge regression Z -> Cs in dual form (n may be < d)
        K = Z @ Z.T
        A = torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=DEV), Cs)
        W = Z.T @ A                                    # d x 13
        Q, _ = torch.linalg.qr(W)
        P = P - (P @ Q) @ Q.T
    return P


def pca_fit(X, k):
    mu = X.mean(0)
    U, S, V = torch.pca_lowrank(X - mu, q=min(k, X.shape[0] - 1, X.shape[1]), center=False)
    return mu, V


def transform(Xtr, Xte, ktr, kte, Ctr, dom, capinv, pca):
    if dom != "none":
        Xtr, Xte = dom_standardise(Xtr, ktr[dom]), dom_standardise(Xte, kte[dom])
    if capinv:
        P = capinv_fit(Xtr, Ctr)
        mu = Xtr.mean(0)
        Xtr, Xte = (Xtr - mu) @ P, (Xte - mu) @ P
    if pca:
        mu, V = pca_fit(Xtr, pca)
        Xtr, Xte = (Xtr - mu) @ V, (Xte - mu) @ V
    return Xtr, Xte


def keys_of(d):
    return {"phone": d.person.values, "phone_zoom": (d.person + "_" + d.zoom).values}


def run_brand(brand):
    d = splits()
    d = d[d.brand == brand].reset_index(drop=True)
    parts = {p: d[d.person == p].reset_index(drop=True) for p in ("raghav", "shashwat")}
    rows = []
    t0 = time.time()
    for feat, view in itertools.product(FEATS, VIEWS):
        X = {p: t(view_matrix(feat, view, parts[p].id.values)) for p in parts}
        C = {p: t(parts[p][STATS].astype(float).fillna(0).values) for p in parts}
        for (src, tgt), dom, ci, pc in itertools.product((("raghav", "shashwat"), ("shashwat", "raghav")), DOMS, CAPINV, PCA):
            try:
                Xtr, Xte = transform(X[src], X[tgt], keys_of(parts[src]), keys_of(parts[tgt]), C[src], dom, ci, pc)
                m = RidgePath().fit(Xtr, t(parts[src].y.values))
                for c in CS:
                    s = m.scores(Xte, c).cpu().numpy()
                    p = 1 / (1 + np.exp(-3 * s))
                    met = binary_metrics(parts[tgt].y.values, p)
                    r = {"brand": brand, "feat": feat, "view": view, "dom": dom, "capinv": ci, "pca": pc, "C": c,
                         "train": src, "test": tgt, "bal_acc": met["bal_acc"], "acc": met["acc"], "auc": met["auc"]}
                    for z in ZOOMS[brand]:
                        mz = (parts[tgt].zoom == z).values
                        r[f"bal_acc_{z}"] = binary_metrics(parts[tgt].y.values[mz], p[mz])["bal_acc"]
                    rows.append(r)
            except Exception as e:  # numerical failure of one config must not stop the grid
                print("config failed", feat, view, dom, ci, pc, repr(e), flush=True)
        print(f"{brand} {feat:18s} {view:7s} done ({time.time() - t0:.0f}s)", flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(RESULTS / brand / "lopo_grid.csv", index=False)
    return g


CFG = ["feat", "view", "dom", "capinv", "pca", "C"]


def summarise(g, brand):
    w = g.pivot_table(index=CFG, columns="train", values="bal_acc").reset_index()
    w.columns = CFG + ["rs", "sr"]          # rs: trained on raghav -> tested on shashwat ; sr: the reverse
    # cross-fitted selection: choose on one direction, report the other
    best_for_rs = w.sort_values("sr", ascending=False).iloc[0]   # chosen WITHOUT shashwat-test labels
    best_for_sr = w.sort_values("rs", ascending=False).iloc[0]   # chosen WITHOUT raghav-test labels
    honest = {"R->S": float(best_for_rs.rs), "S->R": float(best_for_sr.sr)}
    honest["mean"] = float(np.mean(list(honest.values())))
    w["mean"] = (w.rs + w.sr) / 2
    deploy = w.sort_values("mean", ascending=False).iloc[0]       # for the app: best average (uses both)
    # previous final model (no anti-overfitting) for comparison: dinov2_l raw ms, no domain std, no capinv, no pca
    prev = w[(w.feat == "dinov2_l__raw") & (w.view == "ms") & (w.dom == "none") & (w.capinv == 0) & (w.pca == 0)]
    out = {"brand": brand,
           "honest_crossfit": honest,
           "config_used_for_R->S": best_for_rs[CFG].to_dict(), "config_used_for_S->R": best_for_sr[CFG].to_dict(),
           "deploy_config": deploy[CFG].to_dict(), "deploy_lopo": {"R->S": float(deploy.rs), "S->R": float(deploy.sr),
                                                                     "mean": float(deploy["mean"])},
           "previous_final_model_lopo": {"R->S": float(prev.rs.max()), "S->R": float(prev.sr.max()),
                                         "mean_best_C": float(((prev.rs + prev.sr) / 2).max())},
           "lever_effects": {}}
    for lever in ("dom", "capinv", "pca", "view"):
        out["lever_effects"][lever] = {str(k): float(v) for k, v in w.groupby(lever)["mean"].max().items()}
    out["feat_best"] = {k: float(v) for k, v in w.groupby("feat")["mean"].max().items()}
    return out, w


def main():
    summ = {}
    for brand in ("adidas", "jockey"):
        g = run_brand(brand)
        s, w = summarise(g, brand)
        w.to_csv(RESULTS / brand / "lopo_wide.csv", index=False)
        summ[brand] = s
        print(json.dumps(s, indent=1, default=float), flush=True)
    json.dump(summ, open(RESULTS / "lopo_summary.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
