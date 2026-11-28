"""Inference for the de-overfitted consensus models (local web app and app test script).

Recipe (src/fakeprod/consensus.py): grayscale-normalised input, global + local multi-scale view, per-phone x zoom
feature standardisation, ridge head (C=1); DINOv2-B and DINOv2-L probabilities averaged.
Pipeline for one photograph (identical to training): EXIF transpose -> portrait->landscape -> 2048 px long side ->
grayscale normalisation -> 23 multi-scale crops -> frozen encoder -> [global mean, fine+micro mean] -> standardise
with the phone x zoom statistics -> ridge -> P(fake).
Calibration ('domain'): 'raghav' / 'shashwat' (the two training phones), 'pooled' (unknown phone: average of the
two), or 'batch' (unknown phone: statistics of the uploaded batch itself = the leave-one-phone-out setting).
"""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image, ImageOps

from .common import MODELS, RESULTS, SCALES, apply_variant, crop_boxes
from .features import Wrapped

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_ENCODERS: dict = {}


def prepare_image(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.height > img.width:
        img = img.rotate(90, expand=True)
    s = 2048 / max(img.size)
    return img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)


def get_encoder(name, timm_id):
    if name not in _ENCODERS:
        kw = {"img_size": 224} if "dinov2" in timm_id else {}
        enc = Wrapped(name, timm_id, kw).to(DEV).eval()
        _ENCODERS[name] = enc.half() if DEV == "cuda" else enc
    return _ENCODERS[name]


class Member:
    def __init__(self, path):
        z = np.load(path, allow_pickle=True)
        self.meta = json.loads(str(z["meta"]))
        self.a = {k: z[k] for k in z.files if k != "meta"}
        self.enc = get_encoder(self.meta["backbone"], self.meta["timm_id"])

    @torch.no_grad()
    def embed(self, prepared: Image.Image) -> np.ndarray:
        a = apply_variant(prepared, self.meta["variant"])
        crops, scl = [], []
        for si, (_, frac, k) in enumerate(SCALES):
            for b in crop_boxes(a.width, a.height, frac, k):
                crops.append(np.asarray(a.crop(b).resize((224, 224), Image.BICUBIC)))
                scl.append(si)
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(DEV)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            e = self.enc(x).float().cpu().numpy()
        scl = np.array(scl)
        mean = lambda s: e[np.isin(scl, s)].mean(0)
        v = self.meta["view"]
        if v == "gl":
            return np.concatenate([mean([0]), mean([2, 3])])
        if v == "ms":
            return np.concatenate([mean([0]), mean([1]), mean([2]), mean([3])])
        if v == "all":
            return e.mean(0)
        return mean([0])

    def stats(self, domain, zoom):
        if domain in ("raghav", "shashwat"):
            return self.a[f"dmu__{domain}_{zoom}"], self.a[f"dsd__{domain}_{zoom}"]
        mus = [self.a[f"dmu__{p}_{zoom}"] for p in ("raghav", "shashwat")]
        sds = [self.a[f"dsd__{p}_{zoom}"] for p in ("raghav", "shashwat")]
        return np.mean(mus, 0), np.mean(sds, 0)

    def head(self, F, domain, zoom):
        F = np.atleast_2d(F).astype(np.float64)
        if domain == "batch":
            mu, sd = F.mean(0), F.std(0) + 1e-6
        else:
            mu, sd = self.stats(domain, zoom)
        F = (F - mu) / sd
        z = ((F - self.a["mu_x"]) / self.a["sd"] - self.a["zm"]) @ self.a["w"] + float(self.a["tm"])
        return 1 / (1 + np.exp(-3 * z))


class DeployModel:
    """Ensemble of the consensus members for one brand."""

    def __init__(self, brand: str):
        self.brand = brand
        self.members = [Member(p) for p in sorted((MODELS / "deploy").glob(f"{brand}_dinov2_*.npz"))]
        if not self.members:
            raise FileNotFoundError("run: python -m src.fakeprod.consensus")
        summ = json.load(open(RESULTS / "consensus_summary.json"))[brand]
        self.meta = dict(self.members[0].meta, encoders=[m.meta["backbone"] for m in self.members],
                         lopo=summ["lopo_mean_bal_acc"], lopo_rs=summ["lopo_R->S"]["ensemble"]["bal_acc"],
                         lopo_sr=summ["lopo_S->R"]["ensemble"]["bal_acc"], seen=summ["seen_phone_test"]["acc"])
        app_mode = RESULTS / "app_mode_lopo.json"
        if app_mode.exists():
            self.meta["single_unknown"] = json.load(open(app_mode))[brand]["mean_bal_acc"]

    def predict(self, images, zoom: str, domain: str = "pooled"):
        if domain == "batch" and len(images) < 2:
            raise ValueError("batch calibration needs at least 2 photographs (6+ recommended)")
        prepared = [prepare_image(im) for im in images]
        ps = []
        for m in self.members:
            F = np.stack([m.embed(im) for im in prepared])
            ps.append(m.head(F, domain, zoom))
        return np.mean(ps, 0)

    def predict_auto(self, images, zoom: str, min_batch: int | None = None):
        """No user input about the phone: the calibration is chosen automatically per photo.
        EXIF says a training phone -> that phone's statistics; otherwise, if at least `min_batch` photos from unknown
        phones were uploaded together -> calibrate on that batch; otherwise -> average of the training phones.
        Returns (P(fake) array, list of calibration labels)."""
        min_batch = min_batch or AUTO_BATCH_MIN
        phones = [detect_phone(im) for im in images]
        prepared = [prepare_image(im) for im in images]
        feats = [np.stack([m.embed(im) for im in prepared]) for m in self.members]
        p = np.zeros(len(images))
        how = [""] * len(images)
        unknown = [i for i, ph in enumerate(phones) if ph is None]
        groups = {ph: [i for i, x in enumerate(phones) if x == ph] for ph in ("raghav", "shashwat")}
        if len(unknown) >= min_batch:
            groups["batch"] = unknown
        else:
            groups["pooled"] = unknown
        for dom, idx in groups.items():
            if not idx:
                continue
            p[idx] = np.mean([m.head(F[idx], dom, zoom) for m, F in zip(self.members, feats)], 0)
            for i in idx:
                how[i] = CALIB_LABEL[dom] if dom != "batch" else CALIB_LABEL["batch"].format(n=len(idx))
        return p, how


AUTO_BATCH_MIN = 8
CALIB_LABEL = {"raghav": "training phone detected (CMF Phone 1)", "shashwat": "training phone detected (Galaxy S23)",
               "batch": "unknown phone - auto-calibrated on the {n} uploaded photos",
               "pooled": "unknown phone - standard calibration"}


def detect_phone(img: Image.Image):
    """Identify the two training phones from EXIF make/model; None if absent or another phone."""
    try:
        ex = img.getexif()
        s = f"{ex.get(271, '')} {ex.get(272, '')}".lower()  # Make, Model
    except Exception:
        return None
    if "cmf" in s or "nothing" in s:
        return "raghav"
    if "galaxy s23" in s or "sm-s911" in s:
        return "shashwat"
    return None
