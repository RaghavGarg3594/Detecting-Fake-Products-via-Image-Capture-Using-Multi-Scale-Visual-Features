"""Train the final de-overfitted ("deploy") model per brand on ALL photographs of BOTH phones and save it for the app.

Configuration = the LOPO grid's best average configuration (results/lopo_summary.json -> deploy_config).
Saved per brand to models/deploy/<brand>.npz:
  * per-domain statistics (mean/std per phone x zoom, per phone, and pooled) used for the domain standardisation,
  * capture-invariant projection, PCA basis, ridge weights,
  * meta: backbone(s), view, input variant, domain mode, C, decision threshold, LOPO accuracy.
A new phone is handled by "batch calibration": standardising with statistics of a batch of its own (unlabelled)
photographs, exactly as the unseen phone was handled in the LOPO evaluation; without a batch, pooled statistics
of the two training phones are used.
Also reports: (a) seen-phone held-out accuracy of the same recipe (train on dev blocks of both phones, test on the
test blocks); (b) unseen-phone LOPO accuracy (copied from the grid).
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .antioverfit import STATS, capinv_fit, dom_standardise, keys_of, pca_fit, t
from .common import MODELS, RESULTS, ZOOMS
from .features import BACKBONES, MULTISTAGE
from .metrics import binary_metrics
from .probe import RidgePath, splits, view_matrix


def fit_recipe(d, cfg):
    X = t(view_matrix(cfg["feat"], cfg["view"], d.id.values))
    k = keys_of(d)
    stats = {}
    if cfg["dom"] != "none":
        for g in np.unique(k[cfg["dom"]]):
            m = k[cfg["dom"]] == g
            stats[g] = (X[torch.as_tensor(m)].mean(0).cpu().numpy(), (X[torch.as_tensor(m)].std(0) + 1e-6).cpu().numpy())
        X = dom_standardise(X, k[cfg["dom"]])
    pooled = (X.mean(0).cpu().numpy(), (X.std(0) + 1e-6).cpu().numpy())
    P, mu_c = None, None
    if cfg["capinv"]:
        P = capinv_fit(X, t(d[STATS].astype(float).fillna(0).values))
        mu_c = X.mean(0)
        X = (X - mu_c) @ P
    V, mu_p = None, None
    if cfg["pca"]:
        mu_p, V = pca_fit(X, int(cfg["pca"]))
        X = (X - mu_p) @ V
    m = RidgePath().fit(X, t(d.y.values)).set_c(float(cfg["C"]))
    return dict(m=m, stats=stats, P=P, mu_c=mu_c, V=V, mu_p=mu_p, pooled=pooled)


def apply_recipe(R, d, cfg, calib="own"):
    """calib='own': standardise each phone x zoom group with its own statistics (batch calibration)."""
    X = t(view_matrix(cfg["feat"], cfg["view"], d.id.values))
    if cfg["dom"] != "none":
        X = dom_standardise(X, keys_of(d)[cfg["dom"]])
    if R["P"] is not None:
        X = (X - R["mu_c"]) @ R["P"]
    if R["V"] is not None:
        X = (X - R["mu_p"]) @ R["V"]
    return R["m"].predict_proba(X)


CFG = ["feat", "view", "dom", "capinv", "pca", "C"]


def crossbrand_choice(brand):
    """Recipe chosen on the OTHER brand's leave-one-phone-out results (no labels of `brand` used)."""
    import pandas as pd
    other = "jockey" if brand == "adidas" else "adidas"
    wo = pd.read_csv(RESULTS / other / "lopo_wide.csv")
    wb = pd.read_csv(RESULTS / brand / "lopo_wide.csv")
    best = wo.sort_values("mean", ascending=False).iloc[0]
    row = wb.merge(best[CFG].to_frame().T.astype(wb[CFG].dtypes.to_dict()), on=CFG)
    oracle = wb.sort_values("mean", ascending=False).iloc[0]
    return ({k: (best[k].item() if hasattr(best[k], "item") else best[k]) for k in CFG},
            {"R->S": float(row.rs.iloc[0]), "S->R": float(row.sr.iloc[0]), "mean": float(row["mean"].iloc[0])},
            {"R->S": float(oracle.rs), "S->R": float(oracle.sr), "mean": float(oracle["mean"])})


def main():
    summ = json.load(open(RESULTS / "lopo_summary.json"))
    out_dir = MODELS / "deploy"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    allsp = splits()
    for brand in ("adidas", "jockey"):
        cfg, honest, oracle = crossbrand_choice(brand)
        summ[brand]["crossbrand_lopo"] = honest
        summ[brand]["oracle_lopo"] = oracle
        cfg["pca"] = int(cfg["pca"])
        cfg["capinv"] = int(cfg["capinv"])
        d_all = allsp[allsp.brand == brand].reset_index(drop=True)
        # (a) seen-phone held-out test with the same recipe (dev blocks -> test blocks)
        dev, test = d_all[d_all.split == "dev"].reset_index(drop=True), d_all[d_all.split == "test"].reset_index(drop=True)
        R = fit_recipe(dev, cfg)
        p = apply_recipe(R, test, cfg)
        seen = binary_metrics(test.y, p)
        seen_z = {z: binary_metrics(test.y[test.zoom == z], p[(test.zoom == z).values])["acc"] for z in ZOOMS[brand]}
        # (b) final model on everything
        R = fit_recipe(d_all, cfg)
        name = cfg["feat"].split("__")[0]
        variant = cfg["feat"].split("__")[1]
        tid = MULTISTAGE.get(name) or BACKBONES[name][0]
        meta = {"brand": brand, "backbone": name, "timm_id": tid, "multistage": name in MULTISTAGE, "variant": variant,
                "view": cfg["view"], "dom": cfg["dom"], "capinv": cfg["capinv"], "pca": cfg["pca"], "C": cfg["C"],
                "zooms": ZOOMS[brand], "lopo": summ[brand]["crossbrand_lopo"], "honest_lopo": summ[brand]["crossbrand_lopo"],
                "oracle_lopo_optimistic": summ[brand]["oracle_lopo"], "withinbrand_crossfit_pessimistic": summ[brand]["honest_crossfit"],
                "selection": "recipe chosen on the other brand's leave-one-phone-out results",
                "seen_phone_test": {"acc": seen["acc"], "bal_acc": seen["bal_acc"], "auc": seen["auc"], "n": seen["n"],
                                    "per_zoom_acc": seen_z},
                "domain_stats_keys": sorted(R["stats"].keys())}
        arrs = {"w": R["m"].w_.cpu().numpy(), "tm": np.array(float(R["m"].tm)),
                "mu_x": R["m"].mu_x.cpu().numpy(), "sd": R["m"].sd.cpu().numpy(), "zm": R["m"].zm.cpu().numpy(),
                "pooled_mu": R["pooled"][0], "pooled_sd": R["pooled"][1]}
        for k, (mu, sd) in R["stats"].items():
            arrs[f"dmu__{k}"], arrs[f"dsd__{k}"] = mu, sd
        if R["P"] is not None:
            arrs["P"], arrs["mu_c"] = R["P"].cpu().numpy(), R["mu_c"].cpu().numpy()
        if R["V"] is not None:
            arrs["V"], arrs["mu_p"] = R["V"].cpu().numpy(), R["mu_p"].cpu().numpy()
        np.savez(out_dir / f"{brand}.npz", meta=json.dumps(meta, default=float), **arrs)
        report[brand] = meta
        print(brand, json.dumps({k: meta[k] for k in ("backbone", "variant", "view", "dom", "capinv", "pca", "C", "lopo",
                                                     "honest_lopo", "seen_phone_test")}, default=float), flush=True)
    json.dump(report, open(RESULTS / "deploy_models.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
