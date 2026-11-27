"""Explainability: Grad-CAM for fine-tuned CNNs and patch-evidence maps for frozen probes.

  python -m src.fakeprod.explain --brand adidas --ckpt models/adidas/<name>.pth --preds results/adidas/finetune/preds__<name>.csv
Produces figures/<brand>/gradcam_<name>.png: correct and incorrect test predictions per zoom,
each shown as image + heat-map overlay, title = true label / P(fake).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

from .common import FIGURES, ROOT, apply_variant, load_cached
from .finetune import eval_tf
from .plotstyle import FAKE, REAL, plt


def vit_reshape(model):
    npt = getattr(model, "num_prefix_tokens", 1)

    def f(t):
        t = t[:, npt:, :]
        h = w = int(round(t.shape[1] ** 0.5))
        return t.reshape(t.shape[0], h, w, t.shape[2]).permute(0, 3, 1, 2)
    return f


def swin_reshape(t):
    return t.permute(0, 3, 1, 2) if t.dim() == 4 else t


def target_layer(model, timm_id):
    """Returns (target_layers, reshape_transform)."""
    if any(k in timm_id for k in ("vit_", "deit", "dinov2")):
        return [model.blocks[-1].norm1], vit_reshape(model)
    if "swin" in timm_id:
        return [model.layers[-1].blocks[-1].norm2], swin_reshape
    return _cnn_layer(model, timm_id), None


def _cnn_layer(model, timm_id):
    if "convnext" in timm_id:
        return [model.stages[-1]]
    if "efficientnet" in timm_id:
        return [model.conv_head]
    if "resnet" in timm_id:
        return [model.layer4[-1]]
    if "densenet" in timm_id:
        return [model.features.norm5]
    if "mobilenetv3" in timm_id:
        return [model.blocks[-1]]
    raise ValueError("Grad-CAM implemented for CNN backbones only: " + timm_id)


def pick(preds, n_each=2, seed=0):
    """Per zoom: correct-real, correct-fake, and up to n misclassified (most confident errors)."""
    rng = np.random.default_rng(seed)
    out = []
    for z, d in preds.groupby("zoom", sort=False):
        d = d.assign(pred=(d.p >= .5).astype(int))
        for yv in (0, 1):
            ok = d[(d.y == yv) & (d.pred == yv)]
            if len(ok):
                out.append(ok.iloc[rng.integers(len(ok))])
        bad = d[d.y != d.pred].assign(conf=lambda x: (x.p - .5).abs()).sort_values("conf", ascending=False)
        out += [r for _, r in bad.head(n_each).iterrows()]
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--eval", default="test")
    a = ap.parse_args()
    ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    kw = {"img_size": cfg["size"]} if "dinov2" in cfg["timm_id"] else {}
    model = timm.create_model(cfg["timm_id"], pretrained=False, num_classes=1, **kw)
    model.load_state_dict(ck["state_dict"])
    model = model.cuda().eval()
    preds = pd.read_csv(ROOT / a.preds)
    preds = preds[preds["eval"] == a.eval]
    spl = pd.read_csv(ROOT / "data" / "splits.csv").set_index("id")
    sel = pick(preds)
    layers, reshape = target_layer(model, cfg["timm_id"])
    cam = GradCAM(model=model, target_layers=layers, reshape_transform=reshape)
    tf = eval_tf(cfg["size"])
    n = len(sel)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 2.4, rows * 4.9))
    axes = np.atleast_2d(axes)
    for k, (_, r) in enumerate(sel.iterrows()):
        img = apply_variant(load_cached(str(ROOT / spl.loc[r.id, "cache"]), 1024), cfg["variant"])
        x = tf(img).unsqueeze(0).cuda()
        g = cam(input_tensor=x, targets=[BinaryClassifierOutputTarget(1)])[0]
        vis = tf.transforms[1](tf.transforms[0](img))  # resized + centre-cropped PIL view
        rgb = np.asarray(vis).astype(np.float32) / 255.0
        over = show_cam_on_image(rgb, g, use_rgb=True, image_weight=0.55)
        i, j = (k // cols) * 2, k % cols
        ok = int(r.p >= .5) == r.y
        col = REAL if r.y == 0 else FAKE
        axes[i, j].imshow(rgb)
        axes[i, j].set_title(f"{r.zoom} | true {'FAKE' if r.y else 'REAL'}\nP(fake)={r.p:.2f} {'correct' if ok else 'WRONG'}",
                             fontsize=8, color=col if ok else "#e34948")
        axes[i + 1, j].imshow(over)
        for ax in (axes[i, j], axes[i + 1, j]):
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for k in range(n, rows * cols):
        i, j = (k // cols) * 2, k % cols
        axes[i, j].axis("off"); axes[i + 1, j].axis("off")
    fig.tight_layout()
    out = FIGURES / a.brand / f"gradcam_{cfg['arch']}_{cfg['person']}_{a.eval}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    sel.to_csv(out.with_suffix(".csv"), index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
