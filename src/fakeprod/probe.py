"""Frozen-feature experiments: linear probes / SVM / XGBoost on multi-scale embeddings.

Protocols (all leakage-controlled; groups = temporal blocks, see prepare.py):
  cv       : StratifiedGroupKFold(5) on the DEV set of one dataset, repeated for SEEDS
  test     : fit on full DEV set, evaluate on the held-out TEST blocks (reported only, never selected on)
  external : same fitted model evaluated on ALL images of the other person's dataset (same brand)
  combined : fit on DEV of both persons, evaluate TEST of both persons
Hyper-parameter (L2 strength) is chosen by an inner 3-fold grouped CV inside every training set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .common import FEATS, SEEDS, SPLITS, ZOOMS

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)

# ----------------------------------------------------------------------------- data access
_SPL = None
_FEAT_CACHE: dict = {}


def splits() -> pd.DataFrame:
    global _SPL
    if _SPL is None:
        d = pd.read_csv(SPLITS)
        _SPL = d[~d.purged].reset_index(drop=True)
    return _SPL


def load_feat(name: str):
    if name not in _FEAT_CACHE:
        z = np.load(FEATS / f"{name}.npz", allow_pickle=True)
        idx = {k: i for i, k in enumerate(z["ids"])}
        _FEAT_CACHE[name] = (z["emb"], idx, z["scale_of_crop"])
    return _FEAT_CACHE[name]


SCALE_IDX = {"global": [0], "mid": [1], "fine": [2], "micro": [3]}


def view_matrix(feat: str, view: str, ids) -> np.ndarray:
    """Build an image-level feature matrix. view in:
    global|mid|fine|micro   - mean embedding over that scale's crops
    local                   - mean over fine+micro crops
    ms                      - concat of the 4 per-scale means (multi-scale fusion)
    gm / gl                 - global+mid / global+fine+micro concat
    all                     - mean over all crops (multi-crop average)
    """
    parts = []
    for f in feat.split("+"):
        emb, idx, sc = load_feat(f)
        E = emb[[idx[i] for i in ids]].astype(np.float32)
        if f.startswith(("handcrafted", "capture")):
            parts.append(E.reshape(len(ids), -1) if view != "global" else E[:, 0])
            continue
        def m(scales):
            mask = np.isin(sc, [s for k in scales for s in SCALE_IDX[k]])
            return E[:, mask].mean(1)
        if view in SCALE_IDX:
            parts.append(m([view]))
        elif view == "local":
            parts.append(m(["fine", "micro"]))
        elif view == "ms":
            parts += [m([k]) for k in ("global", "mid", "fine", "micro")]
        elif view == "gm":
            parts += [m(["global"]), m(["mid"])]
        elif view == "gl":
            parts += [m(["global"]), m(["fine", "micro"])]
        elif view == "all":
            parts.append(E.mean(1))
        else:
            raise ValueError(view)
    return np.nan_to_num(np.concatenate(parts, 1), nan=0.0, posinf=0.0, neginf=0.0)


# ----------------------------------------------------------------------------- GPU logistic regression
class TorchLR:
    """L2-regularised, class-balanced logistic regression fitted with full-batch LBFGS on GPU."""

    def __init__(self, lam=1e-2, max_iter=200):
        self.lam, self.max_iter = lam, max_iter

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
        y = torch.as_tensor(y, dtype=torch.float32, device=DEV)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        pos = y.mean().clamp(1e-3, 1 - 1e-3)
        sw = torch.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))
        self.w = torch.zeros(X.shape[1], device=DEV, requires_grad=True)
        self.b = torch.zeros(1, device=DEV, requires_grad=True)
        opt = torch.optim.LBFGS([self.w, self.b], lr=1, max_iter=self.max_iter, line_search_fn="strong_wolfe")
        d = X.shape[1]

        def closure():
            opt.zero_grad()
            z = X @ self.w + self.b
            loss = (sw * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).mean()
            loss = loss + self.lam * (self.w ** 2).sum() / d * 100
            loss.backward()
            return loss
        opt.step(closure)
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
        z = ((X - self.mu) / self.sd) @ self.w + self.b
        return torch.sigmoid(z).cpu().numpy()


def strat_key(df):
    return (df.y.astype(str) + "_" + df.zoom).values


RIDGE_C = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


class RidgePath:
    """Class-balanced ridge classifier (targets +-1) solved exactly for a whole lambda path.

    Uses the dual (n x n) or primal (d x d) eigendecomposition, whichever is smaller, so the whole
    regularisation path costs one eigh. lambda = c * mean eigenvalue of the Gram matrix.
    predict_proba returns sigmoid(3*score): monotone, and p >= 0.5 <=> score >= 0.
    """

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
        y = torch.as_tensor(y, dtype=torch.float32, device=DEV)
        pos = y.mean().clamp(1e-3, 1 - 1e-3)
        s = torch.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))
        s = s / s.mean()
        self.mu_x, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu_x) / self.sd
        t = 2 * y - 1
        self.zm = (s[:, None] * Z).sum(0) / s.sum()
        self.tm = (s * t).sum() / s.sum()
        r = s.sqrt()
        Zs, ts = (Z - self.zm) * r[:, None], (t - self.tm) * r
        n, d = Zs.shape
        self.dual = n <= d
        G = Zs @ Zs.T if self.dual else Zs.T @ Zs
        e, U = torch.linalg.eigh(G.double())
        self.e, self.U = e.clamp_min(0).float(), U.float()
        self.base = float(self.e.mean())
        self.Zs = Zs
        self.proj = self.U.T @ (ts if self.dual else Zs.T @ ts)
        return self

    def weights(self, c):
        coef = self.proj / (self.e + c * self.base)
        return self.Zs.T @ (self.U @ coef) if self.dual else self.U @ coef

    @torch.no_grad()
    def scores(self, X, c=None, w=None):
        X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
        Z = (X - self.mu_x) / self.sd - self.zm
        return Z @ (self.weights(c) if w is None else w) + self.tm

    def set_c(self, c):
        self.c, self.w_ = c, self.weights(c)
        del self.Zs, self.U, self.proj
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        return torch.sigmoid(3 * self.scores(X, w=self.w_)).cpu().numpy()


def _bal(yhat, y):
    return 0.5 * ((yhat & (y == 1)).sum() / max(1, (y == 1).sum()) + ((~yhat) & (y == 0)).sum() / max(1, (y == 0).sum()))


def fit_ridge_select(X, y, groups, strat, seed=0):
    best = 0.1
    if len(np.unique(groups)) >= 6:
        acc, cnt = np.zeros(len(RIDGE_C)), 0
        for tr, va in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, strat, groups):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                continue
            m = RidgePath().fit(X[tr], y[tr])
            for k, c in enumerate(RIDGE_C):
                acc[k] += _bal((m.scores(X[va], c) >= 0).cpu().numpy(), y[va])
            cnt += 1
        if cnt:
            best = RIDGE_C[int(np.argmax(acc))]
    return RidgePath().fit(X, y).set_c(best), best


def fit_select(X, y, groups, strat, head="ridge", seed=0):
    """Fit `head` with its regularisation chosen by inner 3-fold grouped CV (balanced accuracy)."""
    if head == "ridge":
        return fit_ridge_select(X, y, groups, strat, seed)
    if head == "lr":
        grid = LAMBDAS
        make = lambda lam: TorchLR(lam)
    elif head == "svm":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        grid = (0.1, 1.0, 10.0)
        make = lambda C: _SK(make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", class_weight="balanced", probability=False)))
    elif head == "xgb":
        from xgboost import XGBClassifier
        grid = (3,)
        make = lambda depth: _SK(XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=0.05, subsample=0.8,
                                               colsample_bytree=0.5, tree_method="hist", device="cuda", verbosity=0))
    else:
        raise ValueError(head)
    ng = len(np.unique(groups))
    if len(grid) > 1 and ng >= 6:
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
        scores = []
        for g in grid:
            accs = []
            for tr, va in cv.split(X, strat, groups):
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                    continue
                p = make(g).fit(X[tr], y[tr]).predict_proba(X[va])
                accs.append(0.5 * (((p >= .5) & (y[va] == 1)).sum() / max(1, (y[va] == 1).sum())
                                   + ((p < .5) & (y[va] == 0)).sum() / max(1, (y[va] == 0).sum())))
            scores.append(np.mean(accs) if accs else 0)
        best = grid[int(np.argmax(scores))]
    else:
        best = grid[len(grid) // 2]
    return make(best).fit(X, y), best


class _SK:
    def __init__(self, m):
        self.m = m

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        try:
            return self.m.predict_proba(X)[:, 1]
        except Exception:
            d = self.m.decision_function(X)
            return 1 / (1 + np.exp(-d))


# ----------------------------------------------------------------------------- vote (patch-level) view
def crop_matrix(feat: str, scale: str, ids):
    emb, idx, sc = load_feat(feat)
    E = emb[[idx[i] for i in ids]].astype(np.float32)
    mask = np.isin(sc, SCALE_IDX[scale])
    E = E[:, mask]
    return E  # [N, k, D]


def get_X(feat, view, ids):
    if view.startswith("vote_"):
        return crop_matrix(feat, view[5:], ids)
    return view_matrix(feat, view, ids)


def fit_predict(Xtr, ytr, gtr, str_, Xte_list, head="ridge", seed=0):
    """Handles both image-level (2D) and patch-vote (3D) matrices."""
    if Xtr.ndim == 3:
        N, k, D = Xtr.shape
        m, lam = fit_select(Xtr.reshape(N * k, D), np.repeat(ytr, k), np.repeat(gtr, k), np.repeat(str_, k), head, seed)
        return [m.predict_proba(X.reshape(-1, D)).reshape(len(X), -1).mean(1) for X in Xte_list], lam, m
    m, lam = fit_select(Xtr, ytr, gtr, str_, head, seed)
    return [m.predict_proba(X) for X in Xte_list], lam, m


# ----------------------------------------------------------------------------- protocols
def subset(person=None, brand=None, split=None, zooms=None):
    d = splits()
    if person is not None:
        d = d[d.person.isin([person] if isinstance(person, str) else person)]
    if brand is not None:
        d = d[d.brand == brand]
    if split is not None:
        d = d[d.split == split]
    if zooms is not None:
        d = d[d.zoom.isin(zooms)]
    return d


def run_cv(feat, view, person, brand, head="ridge", seeds=SEEDS, zooms=None, n_splits=5):
    """Out-of-fold predictions on the DEV set for each seed. Returns DataFrame of oof probs."""
    d = subset(person, brand, "dev", zooms).reset_index(drop=True)
    X = get_X(feat, view, d.id.values)
    y, g, s = d.y.values, d.group.values, strat_key(d)
    rows = []
    for seed in seeds:
        oof = np.full(len(d), np.nan)
        for tr, va in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, s, g):
            (p,), _, _ = fit_predict(X[tr], y[tr], g[tr], s[tr], [X[va]], head, seed)
            oof[va] = p
        rows.append(pd.DataFrame({"id": d.id, "y": y, "zoom": d.zoom, "group": g, "seed": seed, "p": oof}))
    return pd.concat(rows)


def target_standardise(Xs, Xt):
    """Unsupervised domain adaptation: map target features so that their per-dimension mean/std match the
    source training set (uses only UNLABELLED target images; labels are never touched)."""
    axes = tuple(range(Xt.ndim - 1))
    mu_t, sd_t = Xt.mean(axes), Xt.std(axes) + 1e-6
    mu_s, sd_s = Xs.mean(axes), Xs.std(axes) + 1e-6
    return (Xt - mu_t) / sd_t * sd_s + mu_s


def run_holdout(feat, view, person, brand, head="ridge", seed=0, train_zooms=None, test_zooms=None, target_norm=False):
    """Fit on DEV (person may be a list -> combined) and score TEST + external datasets.
    target_norm=True applies unsupervised per-domain standardisation to the external set."""
    persons = [person] if isinstance(person, str) else list(person)
    tr = subset(persons, brand, "dev", train_zooms).reset_index(drop=True)
    te = subset(persons, brand, "test", test_zooms).reset_index(drop=True)
    others = [p for p in ("raghav", "shashwat") if p not in persons]
    ex = subset(others, brand, None, test_zooms).reset_index(drop=True) if others else None
    Xtr = get_X(feat, view, tr.id.values)
    Xs = [get_X(feat, view, te.id.values)] + ([get_X(feat, view, ex.id.values)] if ex is not None and len(ex) else [])
    if target_norm and len(Xs) > 1:
        Xs[1] = target_standardise(Xtr, Xs[1])
    preds, lam, model = fit_predict(Xtr, tr.y.values, tr.group.values, strat_key(tr), Xs, head, seed)
    out = [te.assign(p=preds[0], eval="test")]
    if ex is not None and len(ex):
        out.append(ex.assign(p=preds[1], eval="external"))
    return pd.concat(out)[["id", "person", "brand", "zoom", "y", "group", "split", "p", "eval"]], lam, model


# ----------------------------------------------------------------------------- finalise / save probe
def save_probe(feat, view, person, brand, out_path, seed=0):
    """Fit the ridge probe on the DEV set and save its parameters + metadata (for independent eval)."""
    import json
    from .features import BACKBONES, MULTISTAGE
    persons = [person] if isinstance(person, str) else list(person)
    tr = subset(persons, brand, "dev").reset_index(drop=True)
    X = get_X(feat, view, tr.id.values)
    m, c = fit_ridge_select(X, tr.y.values, tr.group.values, strat_key(tr), seed)
    backs, variant = [], None
    for f in feat.split("+"):
        name, variant = f.split("__")
        if name in MULTISTAGE:
            backs.append({"name": name, "timm_id": MULTISTAGE[name], "multistage": True})
        else:
            backs.append({"name": name, "timm_id": BACKBONES[name][0], "multistage": False})
    meta = {"feat": feat, "view": view, "variant": variant, "backbones": backs, "train_person": "+".join(persons),
            "brand": brand, "ridge_c": c}
    np.savez(out_path, mu=m.mu_x.cpu().numpy(), sd=m.sd.cpu().numpy(), zm=m.zm.cpu().numpy(), w=m.w_.cpu().numpy(),
             tm=float(m.tm), meta=json.dumps(meta))
    return m, meta
