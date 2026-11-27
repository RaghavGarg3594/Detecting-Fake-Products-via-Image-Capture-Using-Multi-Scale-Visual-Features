"""Select finalists (no test-set use), save them, and queue the downstream pipeline stages.

Selection rule (pre-registered): score = mean over persons of 0.5*dev-CV balanced accuracy
+ 0.5*external balanced accuracy (frozen probes) or 0.5*inner-val balanced accuracy + 0.5*external
(fine-tuned nets; their dev-CV is run afterwards for the finalist). Held-out test is ignored.
Writes results/finalists.json + results/<brand>/finalists.json and appends stages to
configs/pipeline_stages.json (picked up by the running orchestrator).
"""
from __future__ import annotations

import json

import pandas as pd

from .common import MODELS, RESULTS, ROOT
from .collect import collect
from .probe import save_probe
from .select import rank

CNNS = ("resnet50", "effnet_b0", "effnet_b2", "effnetv2_s", "convnext_t", "densenet121", "mobilenetv3")


def frozen_table(brand):
    parts = []
    for st in ("screen", "scales", "variants", "heads"):
        f = RESULTS / brand / f"frozen_{st}.csv"
        if f.exists():
            d = pd.read_csv(f)
            d["stage"] = st
            parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    # leakage baselines, handcrafted fusion and patch-vote views are reported but not used as deployable finalists
    d = d[~d.feat.str.contains("capture|handcrafted") & ~d.view.str.startswith("vote")]
    return d.drop_duplicates(subset=["feat", "view", "head", "person"], keep="last")


def wait_for_frozen_lane(max_hours=6):
    """finalize ranks the frozen-lane results, so wait until every frozen-lane stage is done (or gave up)."""
    import time
    lane = ROOT / "configs" / "pipeline_stages_frozen.json"
    if not lane.exists():
        return
    state = RESULTS / "_state"
    t0 = time.time()
    while time.time() - t0 < max_hours * 3600:
        pending = [s["name"] for s in json.load(open(lane))
                   if not (state / f"{s['name']}.done").exists()
                   and not ((state / f"{s['name']}.failed").exists() and int((state / f"{s['name']}.failed").read_text()) >= 2)]
        if not pending:
            return
        print("waiting for frozen lane:", pending, flush=True)
        time.sleep(120)


def main():
    wait_for_frozen_lane()
    stages = json.load(open(ROOT / "configs" / "pipeline_stages.json"))
    names = {s["name"] for s in stages}
    final = []
    summary = {}
    for brand in ("adidas", "jockey"):
        ft = rank(frozen_table(brand))
        ridge = ft[ft["head"] == "ridge"]
        best = ridge.iloc[0]
        feat, view = best.feat, best.view
        summary[brand] = {"frozen": {"feat": feat, "view": view, "cv": best.cv, "ext": best.ext, "sel": best.sel,
                                     "top5": ridge.head(5)[["feat", "view", "cv", "ext", "sel"]].to_dict("records")}}
        MODELS.joinpath(brand).mkdir(parents=True, exist_ok=True)
        for person in ("raghav", "shashwat", ("raghav", "shashwat")):
            pn = person if isinstance(person, str) else "both"
            ck = MODELS / brand / f"probe_{feat.replace('+', '-')}_{view}_{pn}.npz"
            save_probe(feat, view, person, brand, ck)
            logged = RESULTS / brand / "preds" / f"holdout__{feat}__{view}__{'+'.join(person) if not isinstance(person, str) else person}__ridge__all__all.csv"
            final.append({"name": f"{brand}_probe_{pn}", "kind": "probe", "brand": brand, "train_person": pn,
                          "ckpt": str(ck.relative_to(ROOT)).replace("\\", "/"),
                          "logged_preds": str(logged.relative_to(ROOT)).replace("\\", "/") if logged.exists() else ""})
        # fine-tuned finalist
        fs = collect(brand)
        fs = fs[(fs.variant == "raw") & (fs.seed == 0) & (fs.zooms == "all") & (fs.loss == "bce")].copy()
        fs["sel"] = 0.5 * fs.val_bal_acc + 0.5 * fs.ext_bal_acc
        g = fs.groupby("arch").agg(sel=("sel", "mean"), val=("val_bal_acc", "mean"), ext=("ext_bal_acc", "mean"),
                                   n=("person", "nunique")).reset_index()
        g = g[g.n == 2].sort_values("sel", ascending=False)
        arch = g.iloc[0].arch
        cnn = g[g.arch.isin(CNNS)].iloc[0].arch
        summary[brand]["finetune"] = {"arch": arch, "best_cnn": cnn, "ranking": g.round(4).to_dict("records")}
        json.dump(summary[brand], open(RESULTS / brand / "finalists.json", "w"), indent=2, default=float)
        for person in ("raghav", "shashwat"):
            n = f"{arch}_224_raw_{person}_all_bce_s0"
            final.append({"name": f"{brand}_ft_{arch}_{person}", "kind": "finetune", "brand": brand, "train_person": person,
                          "ckpt": f"models/{brand}/{n}.pth", "logged_preds": f"results/{brand}/finetune/preds__{n}.csv"})
        py = ["-m"]
        new = [
            {"name": f"ftcv_{brand}", "cmd": py + ["src.fakeprod.sweep", "--brand", brand, "--archs", arch, "--cv", "--seeds", "0"]},
            {"name": f"ftseeds_{brand}", "cmd": py + ["src.fakeprod.sweep", "--brand", brand, "--archs", arch, "--seeds", "1,2"]},
            {"name": f"ftnorm_{brand}", "cmd": py + ["src.fakeprod.sweep", "--brand", brand, "--archs", arch, "--variants", "norm"]},
        ]
        if cnn != arch:
            new.append({"name": f"ftnormcnn_{brand}", "cmd": py + ["src.fakeprod.sweep", "--brand", brand, "--archs", cnn, "--variants", "norm"]})
        for person in ("raghav", "shashwat"):
            pck = f"models/{brand}/probe_{feat.replace('+', '-')}_{view}_{person}.npz"
            new.append({"name": f"robust_probe_{brand}_{person}", "cmd": py + ["src.fakeprod.robustness", "--kind", "probe", "--ckpt", pck,
                                                                              "--brand", brand, "--person", person, "--name", f"probe_{person}"]})
            n = f"{arch}_224_raw_{person}_all_bce_s0"
            new.append({"name": f"robust_ft_{brand}_{person}", "cmd": py + ["src.fakeprod.robustness", "--kind", "finetune", "--ckpt",
                                                                           f"models/{brand}/{n}.pth", "--brand", brand, "--person", person,
                                                                           "--name", f"ft_{arch}_{person}"]})
            nc = f"{cnn}_224_raw_{person}_all_bce_s0"
            for ev in ("test", "external"):
                new.append({"name": f"gradcam_{brand}_{person}_{ev}", "cmd": py + ["src.fakeprod.explain", "--brand", brand, "--ckpt",
                                                                                  f"models/{brand}/{nc}.pth", "--preds",
                                                                                  f"results/{brand}/finetune/preds__{nc}.csv", "--eval", ev]})
        for s in new:
            if s["name"] not in names:
                stages.append(s)
                names.add(s["name"])
    json.dump(final, open(RESULTS / "finalists.json", "w"), indent=2)
    tail = [{"name": "timing", "cmd": ["-m", "src.fakeprod.timing"]},
            {"name": "independent_eval", "cmd": ["-m", "src.evaluate_independent", "--manifest", "results/finalists.json"]},
            {"name": "collect_ft_final", "cmd": ["-m", "src.fakeprod.collect", "adidas", "jockey"]},
            {"name": "fig_results", "cmd": ["-m", "src.fakeprod.fig_results"]}]
    for s in tail:
        if s["name"] not in names:
            stages.append(s)
    json.dump(stages, open(ROOT / "configs" / "pipeline_stages.json", "w"), indent=1)
    print(json.dumps({b: {"frozen": summary[b]["frozen"]["feat"] + ":" + summary[b]["frozen"]["view"],
                          "finetune": summary[b]["finetune"]["arch"]} for b in summary}, indent=1))


if __name__ == "__main__":
    main()
