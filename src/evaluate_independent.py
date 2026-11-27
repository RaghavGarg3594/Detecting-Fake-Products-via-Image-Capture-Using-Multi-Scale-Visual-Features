"""INDEPENDENT re-evaluation of finalist models.

Written separately from the training code path on purpose: it imports nothing from src.fakeprod.
It rebuilds every test image from the ORIGINAL raw JPEG (EXIF transpose, portrait->landscape,
resize), re-implements photometric normalisation, crop geometry and all metrics (AUC by the
Mann-Whitney rank statistic), reloads saved checkpoints / probe weights, recomputes predictions
and compares them with the predictions logged at training time.

  python -m src.evaluate_independent --manifest results/finalists.json
The manifest lists finalists: {"name", "kind": "finetune"|"probe", "ckpt", "brand", "train_person",
"logged_preds"}. Output: results/independent_eval.csv (+ per-model prediction CSVs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ------------------------------------------------------------------ image reconstruction from RAW
def raw_image(rel_path: str, long_side: int) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(ROOT / "data" / "raw" / rel_path)).convert("RGB")
    if im.height > im.width:
        im = im.rotate(90, expand=True)
    im = im.resize((round(im.width * 2048 / max(im.size)), round(im.height * 2048 / max(im.size))), Image.LANCZOS)
    if long_side != 2048:
        f = long_side / max(im.size)
        im = im.resize((round(im.width * f), round(im.height * f)), Image.BICUBIC)
    return im


def norm_photometric(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float64)
    means = a.mean(axis=(0, 1))
    a = a * (means.mean() / (means + 1e-6))
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    a = (a - y.mean()) / (y.std() + 1e-6) * 48.0 + 128.0
    return np.clip(a, 0, 255).astype(np.uint8)


def variant_arr(im: Image.Image, variant: str) -> np.ndarray:
    a = np.asarray(im)
    if variant == "raw":
        return a
    a = norm_photometric(a)
    if variant == "gray":
        g = np.asarray(Image.fromarray(a).convert("L"))
        a = np.repeat(g[..., None], 3, axis=2)
    return a


def centre_view(a: np.ndarray, size: int) -> np.ndarray:
    im = Image.fromarray(a)
    s = size / min(im.size)
    im = im.resize((max(size, round(im.width * s)), max(size, round(im.height * s))), Image.BICUBIC)
    l, t = (im.width - size) // 2, (im.height - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)))


def scale_crops(a: np.ndarray, frac: float, cap: int):
    h, w = a.shape[:2]
    c = max(16, int(round(frac * min(h, w))))
    if cap == 1:
        y0, x0 = (h - c) // 2, (w - c) // 2
        return [a[y0:y0 + c, x0:x0 + c]]
    nx, ny = max(1, -(-w // c)), max(1, -(-h // c))
    xs = np.linspace(0, w - c, nx).round().astype(int) if nx > 1 else np.array([(w - c) // 2])
    ys = np.linspace(0, h - c, ny).round().astype(int) if ny > 1 else np.array([(h - c) // 2])
    boxes = [(y, x) for y in ys for x in xs]
    if len(boxes) > cap:
        boxes = [boxes[i] for i in np.linspace(0, len(boxes) - 1, cap).round().astype(int)]
    return [a[y:y + c, x:x + c] for y, x in boxes]


# ------------------------------------------------------------------ metrics (own implementation)
def metrics(y, p):
    y, p = np.asarray(y, int), np.asarray(p, float)
    yh = (p >= 0.5).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
    tpr = tp / max(1, tp + fn); tnr = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    ranks = pd.Series(p).rank().values
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")
    return {"n": len(y), "acc": (tp + tn) / len(y), "bal_acc": (tpr + tnr) / 2, "precision": prec, "recall": tpr,
            "f1": 2 * prec * tpr / max(1e-12, prec + tpr), "auc": auc, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


# ------------------------------------------------------------------ parallel image reconstruction
def prefetch(paths, fn, chunk=48, workers=10):
    """Apply fn (decode + pre-process one raw JPEG) in a thread pool, chunk by chunk, preserving order.
    PIL releases the GIL while decoding/resizing, so threads give a real speed-up; chunking bounds memory."""
    from concurrent.futures import ThreadPoolExecutor
    paths = list(paths)
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(paths), chunk):
            yield from ex.map(fn, paths[i:i + chunk])


# ------------------------------------------------------------------ model wrappers
def eval_finetune(spec, rows):
    ck = torch.load(ROOT / spec["ckpt"], map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    kw = {"num_classes": 1}
    if "dinov2" in cfg["timm_id"]:
        kw["img_size"] = cfg["size"]
    model = timm.create_model(cfg["timm_id"], pretrained=False, **kw)
    model.load_state_dict(ck["state_dict"])
    model = model.cuda().eval()
    ps = []
    batch = []

    def prep(path):
        a = variant_arr(raw_image(path, 1024), cfg["variant"])
        return ((centre_view(a, cfg["size"]).astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    for i, x in enumerate(prefetch(rows.path, prep)):
        batch.append(x)
        if len(batch) == 32 or i == len(rows) - 1:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                z = model(torch.from_numpy(np.stack(batch)).cuda()).float().squeeze(1)
            ps.append(torch.sigmoid(z).cpu().numpy())
            batch = []
    return np.concatenate(ps)


SCALES = [(1.0, 1), (0.5, 6), (0.25, 8), (0.125, 8)]


def eval_probe(spec, rows):
    P = np.load(ROOT / spec["ckpt"], allow_pickle=True)
    meta = json.loads(str(P["meta"]))
    backs = {}
    for b in meta["backbones"]:
        if b.get("multistage"):
            kw = {"features_only": True}
        else:
            kw = {"num_classes": 0}
            if "dinov2" in b["timm_id"]:
                kw["img_size"] = 224
        m = timm.create_model(b["timm_id"], pretrained=True, **kw).cuda().eval().half()
        cfg = timm.data.resolve_data_config({}, model=m)
        backs[b["name"]] = (m, np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32))
    feats = []

    def prep(path):
        a = variant_arr(raw_image(path, 2048), meta["variant"])
        return [[np.asarray(Image.fromarray(c).resize((224, 224), Image.BICUBIC)) for c in scale_crops(a, f, k)]
                for f, k in SCALES]
    for crops_by_scale in prefetch(rows.path, prep):
        parts = []
        for b in meta["backbones"]:
            m, mu, sd = backs[b["name"]]
            allc = np.stack([c for cs in crops_by_scale for c in cs]).astype(np.float32) / 255.0
            x = torch.from_numpy(((allc - mu) / sd).transpose(0, 3, 1, 2)).cuda().half()
            with torch.no_grad():
                out = m(x)
                if isinstance(out, (list, tuple)):  # multi-stage: global-average-pool every stage and concatenate
                    out = torch.cat([f.float().mean((2, 3)) for f in out], 1)
                e = out.float().cpu().numpy()
            sizes = [len(cs) for cs in crops_by_scale]
            per_scale = np.split(e, np.cumsum(sizes)[:-1])
            means = {n: s.mean(0) for n, s in zip(["global", "mid", "fine", "micro"], per_scale)}
            v = meta["view"]
            if v == "ms":
                parts += [means[k] for k in ("global", "mid", "fine", "micro")]
            elif v == "global":
                parts.append(means["global"])
            elif v == "local":
                parts.append(np.concatenate([per_scale[2], per_scale[3]]).mean(0))
            elif v == "gm":
                parts += [means["global"], means["mid"]]
            elif v == "gl":
                parts += [means["global"], np.concatenate([per_scale[2], per_scale[3]]).mean(0)]
            elif v == "all":
                parts.append(e.mean(0))
            else:
                parts.append(means[v])
        feats.append(np.concatenate(parts))
    X = np.stack(feats).astype(np.float64)
    z = ((X - P["mu"]) / P["sd"] - P["zm"]) @ P["w"] + float(P["tm"])
    return 1 / (1 + np.exp(-3 * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/finalists.json")
    ap.add_argument("--out", default="results/independent_eval.csv")
    a = ap.parse_args()
    specs = json.load(open(ROOT / a.manifest))
    split = pd.read_csv(ROOT / "data" / "splits.csv")
    split = split[~split.purged]
    out, preds_dir = [], ROOT / "results" / "independent_eval"
    preds_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        sub = split[split.brand == spec["brand"]]
        tp = spec["train_person"]
        persons = ["raghav", "shashwat"] if tp == "both" else [tp]
        evals = {"test": sub[sub.person.isin(persons) & (sub.split == "test")]}
        if tp != "both":
            evals["external"] = sub[~sub.person.isin(persons)]
        logged = pd.read_csv(ROOT / spec["logged_preds"]) if spec.get("logged_preds") else None
        for which, rows in evals.items():
            rows = rows.reset_index(drop=True)
            p = eval_finetune(spec, rows) if spec["kind"] == "finetune" else eval_probe(spec, rows)
            m = metrics(rows.y, p)
            rec = {"name": spec["name"], "brand": spec["brand"], "train_person": tp, "eval": which} | m
            for z in sorted(rows.zoom.unique()):
                mz = rows.zoom.values == z
                if rows.y[mz].nunique() > 1:
                    rec[f"bal_acc_{z}"] = metrics(rows.y[mz], p[mz])["bal_acc"]
            if logged is not None:
                L = logged[logged["eval"] == which].set_index("id").reindex(rows.id)
                lm = metrics(L.y.values, L.p.values)
                rec["logged_bal_acc"] = lm["bal_acc"]
                rec["logged_auc"] = lm["auc"]
                rec["pred_corr"] = float(np.corrcoef(L.p.values, p)[0, 1])
                rec["label_agreement"] = float(((L.p.values >= .5) == (p >= .5)).mean())
                rec["abs_diff_bal_acc"] = abs(lm["bal_acc"] - m["bal_acc"])
            out.append(rec)
            rows.assign(p_independent=p).to_csv(preds_dir / f"{spec['name']}__{which}.csv", index=False)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    pd.DataFrame(out).to_csv(ROOT / a.out, index=False)


if __name__ == "__main__":
    main()
