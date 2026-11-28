"""Combined-data final model per brand: frozen probe vs fine-tuned net vs their equal-weight ensemble.

Decision (no test-set use): the candidate with the highest DEVELOPMENT out-of-fold balanced accuracy
(pooled 5-fold grouped CV on both persons' dev data; ties -> AUC) becomes the final model. Its held-out
test metrics (both persons' test blocks) are then reported, overall, per person and per zoom, with
95% cluster-bootstrap CIs. Ensemble weights are fixed (0.5/0.5), never tuned.
Output: results/<brand>/final_model.json, results/<brand>/final_test_preds.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import RESULTS, ZOOMS
from .metrics import binary_metrics, group_bootstrap_ci


def summarise(d, col):
    m = binary_metrics(d.y, d[col])
    lo, hi = group_bootstrap_ci(d.y, d[col], d.group, n_boot=1000)
    out = {k: m[k] for k in ("n", "acc", "bal_acc", "precision", "recall", "f1", "auc", "tn", "fp", "fn", "tp")}
    out["bal_acc_ci"] = [lo, hi]
    lo, hi = group_bootstrap_ci(d.y, d[col], d.group, metric="acc", n_boot=1000)
    out["acc_ci"] = [lo, hi]
    if m["fp"] + m["fn"] == 0:
        # zero errors: the bootstrap CI degenerates to [1, 1]; use the exact one-sided 95% bound ("rule of three")
        out["acc_ci"] = [1 - 3 / len(d), 1.0]
        out["bal_acc_ci"] = [1 - 3 / min((d.y == 0).sum(), (d.y == 1).sum()), 1.0]
        out["ci_method"] = "rule of three (zero errors)"
    else:
        out["ci_method"] = "class-stratified cluster bootstrap over temporal blocks (1000 resamples)"
    for p in ("raghav", "shashwat"):
        dp = d[d.person == p]
        if len(dp):
            out[f"bal_acc_{p}"] = binary_metrics(dp.y, dp[col])["bal_acc"]
            out[f"acc_{p}"] = binary_metrics(dp.y, dp[col])["acc"]
    for z in d.zoom.unique():
        dz = d[d.zoom == z]
        if dz.y.nunique() > 1:
            out[f"bal_acc_{z}"] = binary_metrics(dz.y, dz[col])["bal_acc"]
            out[f"acc_{z}"] = binary_metrics(dz.y, dz[col])["acc"]
    return out


def main():
    import sys
    brands = sys.argv[1:] or ["adidas", "jockey"]
    for brand in brands:
        if not (RESULTS / brand / "finalists_combined.json").exists():
            print(brand, "skipped: no finalists_combined.json", flush=True)
            continue
        fin = json.load(open(RESULTS / brand / "finalists_combined.json"))
        # the decision needs the fine-tuned model's development OOF predictions: wait (up to 4 h) for its CV run
        import time
        cvf_ = RESULTS / brand / "finetune" / f"cv__{fin['finetune']['arch']}_224_raw_both_all_bce_s0.csv"
        t_wait = time.time()
        while not cvf_.exists() and time.time() - t_wait < 4 * 3600:
            print(brand, "waiting for", cvf_.name, flush=True)
            time.sleep(120)
        feat, view, arch = fin["frozen"]["feat"], fin["frozen"]["view"], fin["finetune"]["arch"]
        tag = f"{feat}__{view}__raghav+shashwat__ridge__all__all"
        pr = pd.read_csv(RESULTS / brand / "preds" / f"holdout__{tag}.csv")
        pr = pr[pr["eval"] == "test"][["id", "person", "zoom", "y", "group", "p"]].rename(columns={"p": "p_probe"})
        ft = pd.read_csv(RESULTS / brand / "finetune" / f"preds__{arch}_224_raw_both_all_bce_s0.csv")
        ft = ft[ft["eval"] == "test"][["id", "p", "p_tta"]].rename(columns={"p": "p_ft", "p_tta": "p_ft_tta"})
        t = pr.merge(ft, on="id", how="inner")
        assert len(t) == len(pr), "test sets of probe and fine-tuned model differ"
        t["p_ens"] = 0.5 * t.p_probe + 0.5 * t.p_ft
        # development OOF evidence
        dev = {}
        cvp = RESULTS / brand / "preds" / f"cv__{tag}.csv"
        if cvp.exists():
            c = pd.read_csv(cvp)
            c = c[c.seed == 0]
            dev["probe"] = binary_metrics(c.y, c.p)
        cvf = RESULTS / brand / "finetune" / f"cv__{arch}_224_raw_both_all_bce_s0.csv"
        if cvf.exists():
            f = pd.read_csv(cvf)
            dev["finetune"] = binary_metrics(f.y, f.p)
            if cvp.exists():
                e = c[["id", "y", "p"]].merge(f[["id", "p"]], on="id", suffixes=("_probe", "_ft"))
                e["p"] = 0.5 * e.p_probe + 0.5 * e.p_ft
                dev["ensemble"] = binary_metrics(e.y, e.p)
        cand = {k: (v["bal_acc"], v["auc"]) for k, v in dev.items()}
        choice = max(cand, key=lambda k: cand[k]) if cand else "probe"
        col = {"probe": "p_probe", "finetune": "p_ft", "ensemble": "p_ens"}[choice]
        res = {"brand": brand, "probe": f"{feat}:{view}", "finetune": arch, "dev_oof": dev, "choice": choice,
               "rule": "highest development out-of-fold balanced accuracy (ties: AUC); test not used",
               "test": {k: summarise(t, c) for k, c in (("probe", "p_probe"), ("finetune", "p_ft"), ("finetune_tta", "p_ft_tta"),
                                                        ("ensemble", "p_ens"))}}
        res["final"] = res["test"][{"probe": "probe", "finetune": "finetune", "ensemble": "ensemble"}[choice]]
        json.dump(res, open(RESULTS / brand / "final_model.json", "w"), indent=2, default=float)
        t.to_csv(RESULTS / brand / "final_test_preds.csv", index=False)
        print(brand, "choice:", choice, "dev:", {k: round(v[0], 4) for k, v in cand.items()},
              "TEST acc/bal_acc:", round(res["final"]["acc"], 4), round(res["final"]["bal_acc"], 4), res["final"]["bal_acc_ci"],
              flush=True)


if __name__ == "__main__":
    main()
