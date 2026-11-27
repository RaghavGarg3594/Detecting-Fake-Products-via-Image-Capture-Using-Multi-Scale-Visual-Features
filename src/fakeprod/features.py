"""Frozen-backbone multi-scale feature extraction.

Each cached image is optionally photometrically normalised (variant), then cut into a fixed set of
square crops at 4 scales (global centre square, mid = 1/2, fine = 1/4, micro = 1/8 of the short
side; see common.SCALES). Every crop is resized to 224x224 and embedded by each frozen backbone.
Per-crop embeddings are stored (fp16) so that scale-pooling, patch voting and fusion can be done
later without touching the GPU again.

Output: data/features/<backbone>__<variant>.npz with
    emb [N, n_crops, D] float16, ids [N], scale_of_crop [n_crops]
Usage: python -m src.fakeprod.features --variant raw --backbones dinov2_s,dinov2_b,...
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .common import FEATS, ROOT, SCALES, SPLITS, apply_variant, crop_boxes, load_cached

BACKBONES = {
    # name: (timm id, kwargs)
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224}),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", {"img_size": 224}),
    "dinov2_l": ("vit_large_patch14_dinov2.lvd142m", {"img_size": 224}),
    "clip_b16": ("vit_base_patch16_clip_224.openai", {}),
    "vit_b16": ("vit_base_patch16_224.augreg2_in21k_ft_in1k", {}),
    "deit_s": ("deit_small_patch16_224.fb_in1k", {}),
    "swin_t": ("swin_tiny_patch4_window7_224.ms_in1k", {}),
    "convnext_t": ("convnext_tiny.fb_in22k_ft_in1k", {}),
    "resnet50": ("resnet50.a1_in1k", {}),
    "effnet_b0": ("efficientnet_b0.ra_in1k", {}),
    "effnetv2_s": ("tf_efficientnetv2_s.in21k_ft_in1k", {}),
    "densenet121": ("densenet121.tv_in1k", {}),
    "mobilenetv3": ("mobilenetv3_large_100.ra_in1k", {}),
}
MULTISTAGE = {"convnext_t_ms": "convnext_tiny.fb_in22k_ft_in1k"}  # FPN-style: pooled stage 1-4 features
CROP = 224


class CropSet(Dataset):
    def __init__(self, df, variant):
        self.paths = [str(ROOT / p) for p in df.cache]
        self.variant = variant

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = apply_variant(load_cached(self.paths[i]), self.variant)
        w, h = img.size
        crops, scl = [], []
        for si, (_, frac, k) in enumerate(SCALES):
            for b in crop_boxes(w, h, frac, k):
                crops.append(np.asarray(img.crop(b).resize((CROP, CROP), 3)))  # bicubic
                scl.append(si)
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)  # uint8 [n,3,H,W]
        return x, torch.tensor(scl)


class Wrapped(torch.nn.Module):
    def __init__(self, name, tid, kw, multistage=False):
        super().__init__()
        self.multistage = multistage
        if multistage:
            self.m = timm.create_model(tid, pretrained=True, features_only=True)
        else:
            self.m = timm.create_model(tid, pretrained=True, num_classes=0, **kw)
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x_uint8):
        x = (x_uint8.float() / 255.0 - self.mean) / self.std
        if self.multistage:
            return torch.cat([f.mean((2, 3)) for f in self.m(x)], 1)
        return self.m(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="raw")
    ap.add_argument("--backbones", default=",".join(list(BACKBONES) + list(MULTISTAGE)))
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    FEATS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SPLITS)
    names = [b for b in a.backbones.split(",") if not (FEATS / f"{b}__{a.variant}.npz").exists()]
    if not names:
        print("all done"); return
    dev = "cuda"
    models = {}
    for n in names:
        if n in MULTISTAGE:
            models[n] = Wrapped(n, MULTISTAGE[n], {}, multistage=True).half().to(dev).eval()
        else:
            tid, kw = BACKBONES[n]
            models[n] = Wrapped(n, tid, kw).half().to(dev).eval()
        print("loaded", n, flush=True)
    dl = DataLoader(CropSet(df, a.variant), batch_size=a.bs, num_workers=12, persistent_workers=False)
    out = {n: [] for n in names}
    scl = None
    t0 = time.time()
    for bi, (x, s) in enumerate(dl):
        B, K = x.shape[:2]
        scl = s[0].numpy()
        x = x.view(B * K, *x.shape[2:]).to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            for n, m in models.items():
                e = m(x.half()).float()
                out[n].append(e.view(B, K, -1).cpu().numpy().astype(np.float16))
        if bi % 50 == 0:
            print(f"{bi * a.bs}/{len(df)}  {time.time() - t0:.0f}s", flush=True)
    for n in names:
        emb = np.concatenate(out[n])
        np.savez(FEATS / f"{n}__{a.variant}.npz", emb=emb, ids=df.id.values, scale_of_crop=scl)
        print("saved", n, emb.shape)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
