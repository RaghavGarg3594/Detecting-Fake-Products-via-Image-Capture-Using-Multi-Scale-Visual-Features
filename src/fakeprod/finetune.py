"""End-to-end fine-tuning of ImageNet-pretrained CNNs / Transformers (timm).

Protocol per run (person, brand, model, seed):
  * training data = DEV set of that person/brand (optionally a zoom subset, or both persons)
  * early-stopping / checkpoint selection on an inner grouped validation split carved out of DEV
    (StratifiedGroupKFold fold 0) - the held-out TEST blocks are never seen
  * final checkpoint evaluated on held-out TEST and on the other person's dataset (external)
  * --cv: 5-fold grouped CV on DEV (out-of-fold predictions), inner val split inside each fold
Augmentations (train only) simulate phone capture variation: random resized crops (framing /
distance), flips + 90 degree rotations (orientation), colour jitter + gamma (lighting / white
balance), grayscale, mild Gaussian blur (focus / hand shake). They are mild enough to keep the
knit texture visible.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .common import IMAGENET_MEAN, IMAGENET_STD, MODELS, RESULTS, ROOT, SPLITS, apply_variant, load_cached, set_seed
from .metrics import binary_metrics

ARCHS = {
    "resnet50": "resnet50.a1_in1k",
    "effnet_b0": "efficientnet_b0.ra_in1k",
    "effnet_b2": "efficientnet_b2.ra_in1k",
    "effnet_b3": "efficientnet_b3.ra2_in1k",
    "effnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "convnext_t": "convnext_tiny.fb_in22k_ft_in1k",
    "densenet121": "densenet121.tv_in1k",
    "mobilenetv3": "mobilenetv3_large_100.ra_in1k",
    "vit_s16": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "vit_b16": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
    "deit_s": "deit_small_patch16_224.fb_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
}


class Gamma:
    def __init__(self, lo=0.7, hi=1.4):
        self.lo, self.hi = lo, hi

    def __call__(self, img):
        g = math.exp(np.random.uniform(math.log(self.lo), math.log(self.hi)))
        return T.functional.adjust_gamma(img, g)


class Rot90:
    def __call__(self, img):
        return img.rotate(90 * np.random.randint(4), expand=True)


def train_tf(size):
    return T.Compose([
        Rot90(),
        T.RandomResizedCrop(size, scale=(0.15, 1.0), ratio=(0.75, 1.333), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.3, 0.03)], p=0.8),
        T.RandomApply([Gamma()], p=0.5),
        T.RandomGrayscale(0.1),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.2))], p=0.2),
        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def eval_tf(size):
    return T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                      T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class ImgDS(Dataset):
    def __init__(self, df, tf, variant, load_side=1024):
        self.p = [str(ROOT / c) for c in df.cache]
        self.y = df.y.values.astype(np.float32)
        self.tf, self.variant, self.side = tf, variant, load_side

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = apply_variant(load_cached(self.p[i], self.side), self.variant)
        return self.tf(img), self.y[i]


def make_model(arch, size):
    kw = {"num_classes": 1}
    if arch.startswith(("vit", "deit", "dinov2", "swin")) and "dinov2" in arch:
        kw["img_size"] = size
    if arch.startswith(("convnext", "vit", "deit", "swin", "effnet", "dinov2")):
        kw["drop_path_rate"] = 0.1
    return timm.create_model(ARCHS[arch], pretrained=True, **kw)


@torch.no_grad()
def predict(model, dl, tta=False, both=False):
    """Returns P(fake); with both=True returns (plain, TTA) from a single pass over the data."""
    model.eval()
    ps, pts = [], []
    for x, _ in dl:
        x = x.cuda(non_blocking=True)
        for fp16 in (True, False):  # fp16 logits can overflow to +/-inf on rare inputs -> recompute that batch in fp32
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                z = model(x).float().squeeze(1)
                if tta or both:
                    zt = (z + model(torch.flip(x, [3])).float().squeeze(1) + model(torch.flip(x, [2])).float().squeeze(1)
                          + model(torch.rot90(x, 1, [2, 3])).float().squeeze(1)) / 4
            if torch.isfinite(z).all() and (not (tta or both) or torch.isfinite(zt).all()):
                break
        ps.append(torch.sigmoid(zt if (tta and not both) else z).cpu().numpy())
        if both:
            pts.append(torch.sigmoid(zt).cpu().numpy())
    return (np.concatenate(ps), np.concatenate(pts)) if both else np.concatenate(ps)


def train_one(tr, va, arch, size, variant, seed, epochs, lr, bs, loss="bce", patience=5, log=print):
    set_seed(seed)
    model = make_model(arch, size).cuda()
    workers = 6
    dl_tr = DataLoader(ImgDS(tr, train_tf(size), variant), batch_size=bs, shuffle=True, num_workers=workers,
                       drop_last=len(tr) > bs, persistent_workers=True, pin_memory=True)
    dl_va = DataLoader(ImgDS(va, eval_tf(size), variant), batch_size=bs * 2, num_workers=workers,
                       persistent_workers=True, pin_memory=True)
    head_names = [n for n, _ in model.named_parameters() if n.startswith(("head", "fc", "classifier"))]
    params = [{"params": [p for n, p in model.named_parameters() if n not in head_names], "lr": lr},
              {"params": [p for n, p in model.named_parameters() if n in head_names], "lr": lr * 10}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    steps = epochs * max(1, len(dl_tr))
    warm = max(1, len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    pos = tr.y.mean()
    pw = torch.tensor((1 - pos) / max(pos, 1e-3)).cuda()
    scaler = torch.amp.GradScaler()
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            if loss == "smooth":
                y = y * 0.9 + 0.05
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(x).float().squeeze(1)
                if loss == "focal":
                    bce = nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
                    pt = torch.exp(-bce)
                    l = ((1 - pt) ** 2 * bce).mean()
                else:
                    l = nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += l.item() * len(y)
            n += len(y)
        pv = predict(model, dl_va)
        m = binary_metrics(va.y.values, pv)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6),
                                                         torch.tensor(va.y.values, dtype=torch.float32)))
        score = m["bal_acc"] - 0.01 * vloss
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_loss": vloss, "val_bal_acc": m["bal_acc"],
                     "val_auc": m["auc"], "secs": time.time() - t0})
        log(f"  ep{ep:02d} train_loss={tot / max(n, 1):.4f} val_loss={vloss:.4f} val_bal_acc={m['bal_acc']:.3f} "
            f"val_auc={m['auc']:.3f} ({time.time() - t0:.0f}s)")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


def inner_split(dev, seed):
    s = (dev.y.astype(str) + "_" + dev.zoom).values
    tr, va = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(dev, s, dev.group))
    return dev.iloc[tr], dev.iloc[va]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", required=True)
    ap.add_argument("--person", required=True, help="raghav | shashwat | both")
    ap.add_argument("--arch", required=True)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--variant", default="raw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--loss", default="bce")
    ap.add_argument("--zooms", default="all")
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    spl = pd.read_csv(SPLITS)
    spl = spl[~spl.purged & (spl.brand == a.brand)].reset_index(drop=True)
    persons = ["raghav", "shashwat"] if a.person == "both" else [a.person]
    zooms = None if a.zooms == "all" else a.zooms.split(",")
    epochs = a.epochs or (30 if a.brand == "adidas" else 12)
    lr = a.lr or (1e-4 if a.arch.startswith(("vit", "deit", "swin", "dinov2", "convnext")) else 3e-4)
    bs = a.bs or (32 if a.size <= 256 else 12)
    name = f"{a.arch}_{a.size}_{a.variant}_{a.person}_{a.zooms.replace(',', '-')}_{a.loss}_s{a.seed}{a.tag}"
    out_dir = RESULTS / a.brand / "finetune"
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / f"{name}{'_cv' if a.cv else ''}.log", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    cfg = vars(a) | {"epochs": epochs, "lr": lr, "bs": bs, "timm_id": ARCHS[a.arch]}
    log(json.dumps(cfg))
    dev = spl[spl.person.isin(persons) & (spl.split == "dev")]
    if zooms:
        dev = dev[dev.zoom.isin(zooms)]
    dev = dev.reset_index(drop=True)
    if a.cv:
        s = (dev.y.astype(str) + "_" + dev.zoom).values
        oof = np.full(len(dev), np.nan)
        for k, (tri, vai) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=a.seed).split(dev, s, dev.group)):
            trf, vaf = inner_split(dev.iloc[tri].reset_index(drop=True), a.seed + 100 + k)
            log(f"fold {k}: train={len(trf)} inner_val={len(vaf)} outer={len(vai)}")
            model, _ = train_one(trf, vaf, a.arch, a.size, a.variant, a.seed, epochs, lr, bs, a.loss, log=log)
            dl = DataLoader(ImgDS(dev.iloc[vai], eval_tf(a.size), a.variant), batch_size=bs * 2, num_workers=8)
            oof[vai] = predict(model, dl)
            del model
            torch.cuda.empty_cache()
        res = dev[["id", "person", "zoom", "y", "group"]].assign(p=oof, seed=a.seed)
        res.to_csv(out_dir / f"cv__{name}.csv", index=False)
        m = binary_metrics(res.y, res.p)
        log("CV " + json.dumps(m, default=float))
        return
    tr, va = inner_split(dev, a.seed)
    log(f"train={len(tr)} inner_val={len(va)}")
    t0 = time.time()
    model, hist = train_one(tr, va, a.arch, a.size, a.variant, a.seed, epochs, lr, bs, a.loss, log=log)
    train_secs = time.time() - t0
    MODELS.joinpath(a.brand).mkdir(parents=True, exist_ok=True)
    ckpt = MODELS / a.brand / f"{name}.pth"
    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, ckpt)
    pd.DataFrame(hist).to_csv(out_dir / f"hist__{name}.csv", index=False)
    test = spl[spl.person.isin(persons) & (spl.split == "test")]
    ext = spl[~spl.person.isin(persons)]
    if zooms:
        test = test[test.zoom.isin(zooms)]
    rows = []
    for which, d in [("test", test), ("external", ext)]:
        if not len(d):
            continue
        dl = DataLoader(ImgDS(d, eval_tf(a.size), a.variant), batch_size=bs * 2, num_workers=8)
        t1 = time.time()
        p, pt = predict(model, dl, both=True)
        ms_per_img = 1000 * (time.time() - t1) / len(d)
        rows.append(d[["id", "person", "zoom", "y", "group", "split"]].assign(p=p, p_tta=pt, eval=which))
        m, mt = binary_metrics(d.y, p), binary_metrics(d.y, pt)
        log(f"{which}: " + json.dumps({k: round(v, 4) for k, v in m.items()}) + f"  TTA bal_acc={mt['bal_acc']:.4f}"
            f"  ({ms_per_img:.1f} ms/img incl. loading)")
    pd.concat(rows).to_csv(out_dir / f"preds__{name}.csv", index=False)
    # pure model latency (batch 1, GPU, no I/O)
    x = torch.randn(1, 3, a.size, a.size).cuda()
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(50):
            model(x)
        torch.cuda.synchronize()
    lat = (time.time() - t1) / 50 * 1000
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log(f"latency_ms_bs1={lat:.2f} params_M={n_params:.1f} train_secs={train_secs:.0f} best_epoch="
        f"{int(np.argmax([h['val_bal_acc'] - 0.01 * h['val_loss'] for h in hist]))}")
    json.dump(cfg | {"latency_ms": lat, "params_M": n_params, "train_secs": train_secs, "ckpt": str(ckpt.relative_to(ROOT))},
              open(out_dir / f"cfg__{name}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
