"""Canonical v4.8 FDAC-MG M07 Strict fold predictor."""
from hashlib import sha256
from numbers import Integral

import numpy as np
from threadpoolctl import threadpool_limits

from v36_features import fc_pearson
from v40_features import shrink_corr, spectral, vec
from v40_models import apply_cal, calibrate
from v41_geometry import prepare_matrices
from v42_models import Context, scale
from v45_models import lag, skew, sym, upper
from v46_models import source_graph, strict_splits
from v46_solver import score as logistic_score

MODEL = "M07_FDAC_MG_High"
LAGS = (1, 2, 3)
LAG_WEIGHTS = (0.5, 0.3, 0.2)
DYNAMIC_BUDGET = 0.18
C_REG = 0.001
STATIC_DIM = 8244
GRAPH_DIM = 4005
FEATURE_DIM = STATIC_DIM + GRAPH_DIM


def multilag_anti(bold):
    """Use the archived v4.8 lag convention on each scan independently."""
    first = skew(lag(bold)).astype(np.float32)
    x = bold - bold.mean(axis=-1, keepdims=True)
    x = x / x.std(axis=-1, keepdims=True).clip(1e-8)

    def higher_lag(frames):
        cross = x[:, :, frames:] @ x[:, :, :-frames].swapaxes(-1, -2)
        return skew(cross / (x.shape[-1] - frames)).astype(np.float32)

    return sum(alpha * a for alpha, a in zip(
        LAG_WEIGHTS, (first, *(higher_lag(t) for t in LAGS[1:])),
    )).astype(np.float32)


def prepare_features(bold):
    """Compute scan-local static matrices and the whitened multi-lag matrix."""
    fc = fc_pearson(bold)
    corr = shrink_corr(fc)
    features = prepare_matrices({"fc": fc, "corr": corr, "log": vec(spectral(corr, "log"))})
    features.pop("power")
    anti = multilag_anti(bold)
    eigenvalues, basis = np.linalg.eigh(corr)
    white = (basis * (eigenvalues.clip(1e-5) ** -0.5)[:, None, :]) @ basis.swapaxes(-1, -2)
    features["multi_omega"] = skew(white @ anti @ white).astype(np.float32)
    return features


def _fit_subset(bold, features, y, fit_ids, eval_ids, seed, *, c_reg=C_REG):
    # Stamp all labels outside this fit as unavailable, including calibration labels.
    allowed = np.full(len(y), -1, dtype=np.int64)
    allowed[fit_ids] = y[fit_ids]
    ctx = Context(bold, features, allowed, np.full(len(y), "POOLED"), fit_ids, eval_ids, seed, "cpu")
    design, spec, static = ctx.base(False)
    graph = source_graph(ctx, False)
    omega = features["multi_omega"][ctx.ids]
    edges = upper(sym(graph @ omega - omega @ graph))
    dynamic = scale(edges, ctx.n, np.sqrt(DYNAMIC_BUDGET))
    if (static.shape[1], dynamic.shape[1]) != (STATIC_DIM, GRAPH_DIM):
        raise ValueError("FDAC-MG static or graph block has the wrong size")
    x = np.concatenate((static, dynamic), axis=1)
    score = logistic_score(design, spec, x, c_reg)
    if not np.isfinite(score).all():
        raise FloatingPointError("FDAC-MG produced a nonfinite score")
    return score, {
        "site_supervision": False,
        "static_feature_dim": STATIC_DIM,
        "feature_dim": FEATURE_DIM,
        "dynamic_block_dims": [GRAPH_DIM],
        "dynamic_readout": "source_disease_graph_commutator",
        "dynamic_squared_budget": DYNAMIC_BUDGET,
        "config": {"readout": "graph", "multilag": True, "C": c_reg},
        "graph_sha": sha256(np.ascontiguousarray(graph).tobytes()).hexdigest(),
        "solver": design.solver_audit,
    }


def predict_prepared(bold, features, y, train, target, *, seed=42):
    """Use a prepared collection and explicit disjoint subject indices."""
    train = np.asarray(train)
    target = np.asarray(target)
    if np.intersect1d(train, target).size:
        raise ValueError("FDAC-MG requires disjoint source and target subjects")
    splits = strict_splits(train, y, seed, 2)
    inner = [_fit_subset(bold, features, y, a, b, seed) for a, b in splits]
    cal = calibrate(np.concatenate([z for z, _ in inner]), np.concatenate([y[b] for _, b in splits]))
    score, outer = _fit_subset(bold, features, y, train, target, seed)
    return score, apply_cal(score, cal), {
        "model": MODEL,
        "lags": list(LAGS),
        "lag_weights": list(LAG_WEIGHTS),
        "site_supervision": False,
        "calibration": cal.tolist(),
        "inner_splits": [{"train": a.tolist(), "eval": b.tolist()} for a, b in splits],
        "inner_diagnostics": [audit for _, audit in inner],
        "outer_diagnostics": outer,
    }


def predict_fold(x_train, y_train, x_target, *, threads=4):
    """Fit on source ROI-BOLD and diagnoses, then predict one scan or a batch."""
    if not isinstance(threads, Integral) or threads < 1:
        raise ValueError("threads must be a positive integer")
    train, target = (np.asarray(a, dtype=np.float32) for a in (x_train, x_target))
    if target.ndim == 2:
        target = target[None]
    if (train.ndim != 3 or target.ndim != 3 or train.shape[1:] != (90, 140) or
            target.shape[1:] != (90, 140) or not len(target)):
        raise ValueError("Expected preprocessed [N,90,140] ROI-BOLD")
    y = np.asarray(y_train)
    if (y.shape != (len(train),) or not np.isin(y, [0, 1]).all() or
            min(np.count_nonzero(y == group) for group in (0, 1)) < 5):
        raise ValueError("Expected at least five source subjects per binary class")
    bold = np.concatenate((train, target))
    if not np.isfinite(bold).all():
        raise ValueError("ROI-BOLD must be finite")
    labels = np.r_[y.astype(np.int64), np.full(len(target), -1, dtype=np.int64)]
    with threadpool_limits(limits=int(threads)):
        features = prepare_features(bold)
        return predict_prepared(
            bold, features, labels, np.arange(len(train)), np.arange(len(train), len(bold)),
        )
