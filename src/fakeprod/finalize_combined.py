"""Select the best COMBINED-data model per brand (trained on both persons' data) without using the test set,
save it, and queue its verification stages (multi-seed, CV, robustness, independent re-evaluation).

Frozen probes: rank by combined development CV balanced accuracy (mean over 3 seeds), tie-break by CV AUC.
Fine-tuned nets (person='both'): rank by inner-validation balanced accuracy, tie-break by inner-val AUC proxy
(smaller params). Writes results/<brand>/finalists_combined.json and results/finalists_combined.json.
"""
from __future__ import annotations

import json

import pandas as pd

from .collect import collect
from .common import MODELS, RESULTS, ROOT
from .probe import save_probe


def main():
    lane_f = ROOT / "configs" / "pipeline_stages_combined.json"
    lane = json.load(open(lane_f))
    names = {s["name"] for s in lane}
    manifest = []
    for brand in ("adidas", "jockey"):
        d = pd.read_csv(RESULTS / brand / "frozen_combinedcv.csv")
        d = d.sort_values(["cv_bal_acc", "cv_auc"], ascending=False)
        best = d.iloc[0]
        ck = MODELS / brand / f"probe_combined_{best.feat}_{best.view}.npz"
        save_probe(best.feat, best.view, ["raghav", "shashwat"], brand, ck)
        fs = collect(brand)
        fb = fs[(fs.person == "both") & (fs.variant == "raw") & (fs.zooms == "all") & (fs.seed == 0)].copy()
        fb = fb.sort_values(["val_bal_acc", "params_M"], ascending=[False, True])
        arch = fb.iloc[0].arch
        info = {"frozen": {"feat": best.feat, "view": best.view, "cv_bal_acc": best.cv_bal_acc, "cv_auc": best.cv_auc,
                           "ranking": d.head(8)[["feat", "view", "cv_bal_acc", "cv_auc"]].to_dict("records")},
                "finetune": {"arch": arch, "ranking": fb[["arch", "val_bal_acc", "params_M"]].to_dict("records")}}
        json.dump(info, open(RESULTS / brand / "finalists_combined.json", "w"), indent=2, default=float)
        logged = RESULTS / brand / "preds" / f"holdout__{best.feat}__{best.view}__raghav+shashwat__ridge__all__all.csv"
        manifest.append({"name": f"{brand}_combined_probe", "kind": "probe", "brand": brand, "train_person": "both",
                         "ckpt": str(ck.relative_to(ROOT)).replace("\\", "/"),
                         "logged_preds": str(logged.relative_to(ROOT)).replace("\\", "/")})
        n = f"{arch}_224_raw_both_all_bce_s0"
        manifest.append({"name": f"{brand}_combined_ft_{arch}", "kind": "finetune", "brand": brand, "train_person": "both",
                         "ckpt": f"models/{brand}/{n}.pth", "logged_preds": f"results/{brand}/finetune/preds__{n}.csv"})
        py = ["-m"]
        new = [
            {"name": f"ftboth_seeds_{brand}", "cmd": py + ["src.fakeprod.sweep", "--brand", brand, "--persons", "both", "--archs", arch, "--seeds", "1,2"]},
            {"name": f"ftboth_cv_{brand}", "cmd": py + ["src.fakeprod.sweep", "--brand", brand, "--persons", "both", "--archs", arch, "--cv", "--seeds", "0"]},
            {"name": f"robust_combined_probe_{brand}", "cmd": py + ["src.fakeprod.robustness", "--kind", "probe", "--ckpt",
                                                                     str(ck.relative_to(ROOT)).replace("\\", "/"), "--brand", brand,
                                                                     "--person", "both", "--name", "combined_probe"]},
            {"name": f"robust_combined_ft_{brand}", "cmd": py + ["src.fakeprod.robustness", "--kind", "finetune", "--ckpt",
                                                                  f"models/{brand}/{n}.pth", "--brand", brand, "--person", "both",
                                                                  "--name", f"combined_ft_{arch}"]},
            {"name": f"gradcam_combined_{brand}", "cmd": py + ["src.fakeprod.explain", "--brand", brand, "--ckpt",
                                                               f"models/{brand}/{n}.pth", "--preds",
                                                               f"results/{brand}/finetune/preds__{n}.csv", "--eval", "test"]},
        ]
        for s in new:
            if s["name"] not in names:
                lane.append(s)
                names.add(s["name"])
        print(brand, info["frozen"]["feat"], info["frozen"]["view"], round(best.cv_bal_acc, 4), "| ft:", arch, flush=True)
    json.dump(manifest, open(RESULTS / "finalists_combined.json", "w"), indent=2)
    for s in [{"name": "ensemble_combined", "cmd": ["-m", "src.fakeprod.ensemble"]},
              {"name": "independent_eval_combined", "cmd": ["-m", "src.evaluate_independent", "--manifest",
                                                            "results/finalists_combined.json", "--out", "results/independent_eval_combined.csv"]}]:
        if s["name"] not in names:
            lane.append(s)
    json.dump(lane, open(lane_f, "w"), indent=1)


if __name__ == "__main__":
    main()
