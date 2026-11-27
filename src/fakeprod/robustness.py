"""Robustness of finalist models to capture-quality degradations (phone / lighting quality).

Perturbations are applied to the held-out TEST images before the normal inference pipeline:
  blur (Gaussian sigma 1, 2, 4 px at 1024-px scale), dark (x0.6, x0.4), bright (x1.4),
  noise (sigma 8, 16, 32), jpeg (q 30, 10), lowres (downscale 0.5 / 0.25 then upscale), clean.
  python -m src.fakeprod.robustness --kind finetune|probe --ckpt <path> --brand <b> --person <p> --name <label>
"""
from __future__ import annotations

import argparse
import io
import json

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageFilter

from .common import RESULTS, ROOT, SCALES, SPLITS, apply_variant, crop_boxes, load_cached
from .metrics import binary_metrics


def _noise(im, s):
    rng = np.random.default_rng(int(s) * 7919 + im.width)
    a = np.asarray(im).astype(np.float32) + rng.normal(0, s, (im.height, im.width, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _jpeg(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def _scale(im, f):
    return Image.fromarray(np.clip(np.asarray(im).astype(np.float32) * f, 0, 255).astype(np.uint8))


def _low(im, f):
    return im.resize((int(im.width * f), int(im.height * f)), Image.BILINEAR).resize(im.size, Image.BILINEAR)


PERTURB = {
    "clean": lambda im: im,
    "blur_s1": lambda im: im.filter(ImageFilter.GaussianBlur(1 * im.width / 1024)),
    "blur_s2": lambda im: im.filter(ImageFilter.GaussianBlur(2 * im.width / 1024)),
    "blur_s4": lambda im: im.filter(ImageFilter.GaussianBlur(4 * im.width / 1024)),
    "dark_0.6": lambda im: _scale(im, 0.6),
    "dark_0.4": lambda im: _scale(im, 0.4),
    "bright_1.4": lambda im: _scale(im, 1.4),
    "noise_8": lambda im: _noise(im, 8),
    "noise_16": lambda im: _noise(im, 16),
    "noise_32": lambda im: _noise(im, 32),
    "jpeg_q30": lambda im: _jpeg(im, 30),
    "jpeg_q10": lambda im: _jpeg(im, 10),
    "lowres_0.5": lambda im: _low(im, 0.5),
    "lowres_0.25": lambda im: _low(im, 0.25),
}


def run_finetune(ckpt, test):
    from .finetune import eval_tf
    ck = torch.load(ROOT / ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    kw = {"num_classes": 1}
    if "dinov2" in cfg["timm_id"]:
        kw["img_size"] = cfg["size"]
    m = timm.create_model(cfg["timm_id"], pretrained=False, **kw)
    m.load_state_dict(ck["state_dict"])
    m = m.cuda().eval()
    tf = eval_tf(cfg["size"])
    imgs = [load_cached(str(ROOT / c), 1024) for c in test.cache]
    res = {}
    for name, f in PERTURB.items():
        ps = []
        for i in range(0, len(imgs), 32):
            x = torch.stack([tf(apply_variant(f(im), cfg["variant"])) for im in imgs[i:i + 32]]).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ps.append(torch.sigmoid(m(x).float().squeeze(1)).cpu().numpy())
        res[name] = np.concatenate(ps)
    return res


def probe_features(backs, meta, img):
    crops, scl = [], []
    for si, (_, frac, k) in enumerate(SCALES):
        for b in crop_boxes(img.width, img.height, frac, k):
            crops.append(np.asarray(img.crop(b).resize((224, 224), 3)))
            scl.append(si)
    x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).cuda()
    scl = np.array(scl)
    parts = []
    for bm in backs:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            e = bm(x.half()).float().cpu().numpy()
        mean = lambda s: e[np.isin(scl, s)].mean(0)
        v = meta["view"]
        if v == "ms":
            parts += [mean([0]), mean([1]), mean([2]), mean([3])]
        elif v == "global":
            parts.append(mean([0]))
        elif v == "local":
            parts.append(mean([2, 3]))
        elif v == "gl":
            parts += [mean([0]), mean([2, 3])]
        elif v == "gm":
            parts += [mean([0]), mean([1])]
        elif v == "all":
            parts.append(e.mean(0))
        else:
            parts.append(mean([{"mid": 1, "fine": 2, "micro": 3}[v]]))
    return np.concatenate(parts)


def load_probe(ckpt):
    from .features import Wrapped
    P = np.load(ROOT / ckpt, allow_pickle=True)
    meta = json.loads(str(P["meta"]))
    backs = [Wrapped(b["name"], b["timm_id"], {"img_size": 224} if "dinov2" in b["timm_id"] else {},
                     multistage=b.get("multistage", False)).half().cuda().eval() for b in meta["backbones"]]
    return P, meta, backs


def run_probe(ckpt, test):
    P, meta, backs = load_probe(ckpt)
    paths = [str(ROOT / c) for c in test.cache]  # loaded lazily: holding ~800 2048-px images would need ~7.5 GB RAM
    res = {}
    for name, f in PERTURB.items():
        X = np.stack([probe_features(backs, meta, apply_variant(f(load_cached(p)), meta["variant"])) for p in paths])
        z = ((X - P["mu"]) / P["sd"] - P["zm"]) @ P["w"] + float(P["tm"])
        res[name] = 1 / (1 + np.exp(-3 * z))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--brand", required=True)
    ap.add_argument("--person", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    s = pd.read_csv(SPLITS)
    s = s[~s.purged & (s.brand == a.brand) & (s.split == "test")]
    if a.person != "both":
        s = s[s.person == a.person]
    s = s.reset_index(drop=True)
    res = (run_finetune if a.kind == "finetune" else run_probe)(a.ckpt, s)
    rows = []
    for name, p in res.items():
        m = binary_metrics(s.y, p)
        row = {"model": a.name, "brand": a.brand, "person": a.person, "perturbation": name} | m
        for z in s.zoom.unique():
            mz = (s.zoom == z).values
            row[f"bal_acc_{z}"] = binary_metrics(s.y[mz], p[mz])["bal_acc"]
        rows.append(row)
        print(name, round(m["bal_acc"], 4), round(m["auc"], 4), flush=True)
    out = RESULTS / a.brand / "robustness.csv"
    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[old.model != a.name], df])
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
