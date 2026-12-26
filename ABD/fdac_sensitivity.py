"""Frozen STRICT22 sensitivity grid for FDAC shrinkage, temporal weights and basis rank."""
from dataclasses import replace

import numpy as np
from sklearn.covariance import oas

from fdac_mg import multilag_anti
from fdac_v50 import RECIPES, SourceFit
from v36_features import fc_pearson
from v40_features import matrix, shrink_corr, vec
from v40_models import apply_cal, calibrate
from v41_geometry import prepare_matrices
from v45_models import lag, skew, upper
from v46_models import strict_splits
from v46_solver import score as logistic_score

FLOOR = 1e-5
DEFAULT = (.5, .3, .2)
SINGLE = (1., 0., 0.)
UNIFORM = (1./3,)*3
ALPHAS = (.0, .05, .10, .20, .30, .50, "OAS")
RECIPES_S = {
    **{f"S{i:02}": (a, DEFAULT, 8) for i, a in enumerate(ALPHAS, 1)},
    **{f"L{i:02}": (.15, w, 8) for i, w in enumerate(
        ((.7, .2, .1), (.2, .3, .5), (0., 1., 0.), (0., 0., 1.)), 3)},
    "I05_L01": (.05, SINGLE, 8), "I05_L02": (.05, UNIFORM, 8),
    "I30_L01": (.30, SINGLE, 8), "I30_L02": (.30, UNIFORM, 8),
    **{f"R{i:02}": (.15, DEFAULT, rank) for i, rank in enumerate((4, 6, 12, 16), 1)},
}
CORE = tuple(RECIPES_S)[:11]
EXTRA = tuple(RECIPES_S)[11:]
REFERENCE = RECIPES["V06"][0]
ALIASES = {"S00": "V06", "L00": "V06", "L01": "V03", "L02": "A07", "R00": "V06"}


def oas_corr(x):
    cov, alpha = zip(*(oas(a.T, assume_centered=False) for a in x))
    cov = np.stack(cov).astype(np.float32)
    d = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    if np.any(d <= 0):
        raise ValueError("A single-scan OAS covariance has a zero diagonal")
    corr = cov / (d[:, :, None] * d[:, None, :])
    i = np.arange(corr.shape[1])
    corr[:, i, i] = 1.
    return (corr + corr.swapaxes(-1, -2)) * .5, np.asarray(alpha)


def prepare(x):
    fc = fc_pearson(x)
    r = matrix(fc, cor=True)
    center = x - x.mean(-1, keepdims=True)
    std = center / center.std(-1, keepdims=True).clip(1e-8)
    lags = [skew(lag(x)).astype(np.float32)]
    for tau in (2, 3):
        lags.append(skew((std[:, :, tau:] @ std[:, :, :-tau].swapaxes(-1, -2)) / (x.shape[-1] - tau)))
    recipes = [(.15, DEFAULT, 8), *RECIPES_S.values()]
    raw = {DEFAULT: multilag_anti(x)}
    for weights in dict.fromkeys(w for _, w, _ in recipes):
        if weights not in raw:
            raw[weights] = sum((w * d for w, d in zip(weights, lags) if w), start=np.zeros_like(lags[0]))
    banks, diagnostics = {}, {}
    for alpha in dict.fromkeys(a for a, _, _ in recipes):
        alpha_values = None
        if alpha == "OAS":
            corr, alpha_values = oas_corr(x)
        else:
            corr = shrink_corr(fc) if alpha == .15 else (1-alpha)*r + alpha*np.eye(90, dtype=np.float32)
        vals, axes = np.linalg.eigh(corr)
        repaired = vals.clip(FLOOR)
        tr_axis = axes.swapaxes(-1, -2)
        log = (axes * np.log(repaired)[:, None, :]) @ tr_axis
        white = (axes * (repaired ** -.5)[:, None, :]) @ tr_axis
        # Share the scan-local matrices across lag recipes.
        base = prepare_matrices({"fc": fc, "corr": corr, "log": vec(log)})
        base.pop("power")
        weights = dict.fromkeys(w for a, w, _ in recipes if alpha == a)
        for w in weights:
            lag_matrix = raw[w]
            omega = skew(white @ lag_matrix @ white).astype(np.float32)
            key = alpha, w
            banks[key] = {**base, "multi_raw": lag_matrix, "multi_omega": omega}
            pre = vals[:, -1] / np.where(vals[:, 0] > 0, vals[:, 0], np.nan)
            diagnostics[key] = {
                "min_eigen_before": vals[:, 0], "min_eigen_after": repaired[:, 0],
                "condition_before_positive": pre, "condition_after": repaired[:, -1]/repaired[:, 0],
                "repair_fraction": np.mean(vals < FLOOR, axis=1),
                "whitening_operator_norm": repaired[:, 0] ** -.5,
                "omega_frobenius": np.linalg.norm(omega, axis=(1, 2)),
            }
            if alpha_values is not None:
                diagnostics[key]["oas_shrinkage"] = alpha_values
        print(f"[S_MATRIX_READY] alpha {alpha}", flush=True)
    return banks, diagnostics


def reference_static(fit, rank):
    if rank == 8:
        return fit.static
    spec = replace(fit.spec, rank=rank)
    compact = fit.base.blocks(spec)
    if len(compact) != 4 or any(a.shape[1] != rank*(rank+1)//2 for a in compact):
        raise ValueError("Unexpected disease-basis compact representation")
    return np.concatenate([fit.static[:, :8100], *[a*.6*np.sqrt(4005/a.shape[1])/2 for a in compact]],
                          axis=1).astype(np.float32)


def select_fit(x, features, y, train, target, seed, stage, ids):
    raw = {}
    keys = dict.fromkeys(RECIPES_S[v][:2] for v in ids)
    for key in keys:
        fit = SourceFit(x, features[key], y, train, target, seed, stage)
        blocks = [w*a for _, a, w in fit.dynamic(True, "triple")]
        for v in ids:
            a, w, rank = RECIPES_S[v]
            if key != (a, w):
                continue
            matrix = np.concatenate([reference_static(fit, rank), *blocks], axis=1)
            c = REFERENCE.c(len(train), stage)
            if matrix.shape[1] != 8100 + 4*(rank*(rank+1)//2) + 3*4005:
                raise ValueError("Sensitive variant dimension differs")
            z = logistic_score(fit.base, fit.spec, matrix, c)
            raw[v] = z, {"n_fit": len(train), "C_fit": c, "feature_dim": matrix.shape[1], "rank": rank,
                         "alpha": a, "lag_weights": list(w), "graph_sha": fit.graph_sha}
        del fit
    return raw


def summarize(diagnostics, indices):
    out = {}
    for k, arr in diagnostics.items():
        values = arr[indices]
        ok = values[np.isfinite(values)]
        out[k] = {"finite": len(ok), "total": len(values),
                  "min": float(ok.min()) if len(ok) else None, "max": float(ok.max()) if len(ok) else None,
                  "median": float(np.median(ok)) if len(ok) else None,
                  "mean": float(ok.mean()) if len(ok) else None}
    return out


def predict(x, features, diagnostics, y, job, ids, spectra=True):
    from fdac_supplement_c import spectral_audit

    train, target = (np.asarray(job[k]) for k in ("train", "eval"))
    seed = job["seed"]
    folds = strict_splits(train, y, seed, 2)
    validation = [select_fit(x, features, y, a, b, seed, "inner", ids) for a, b in folds]
    outer = select_fit(x, features, y, train, target, seed, "outer", ids)
    paired_y = np.concatenate([y[b] for _, b in folds])
    data, graph = {}, {}
    for v in ids:
        z, audit = outer[v]
        cal = calibrate(np.concatenate([fold[v][0] for fold in validation]), paired_y)
        cfg = RECIPES_S[v][:2]
        data[v] = z, apply_cal(z, cal), {**audit, "site_supervision": False, "calibration": cal.tolist(),
                       "inner_splits": [{"train": a.tolist(), "eval": b.tolist()} for a,b in folds],
                       "inner_audit": [t[v][1] for t in validation],
                       "matrix_source": summarize(diagnostics[cfg], train),
                       "matrix_target": summarize(diagnostics[cfg], target)}
    if spectra:
        for v in ("S00", *(v for v in ids if v.startswith("S"))):
            key = (.15, DEFAULT) if v == "S00" else RECIPES_S[v][:2]
            fit = SourceFit(x, features[key], y, train, target, seed, "outer")
            graph[v] = spectral_audit(fit, ("C00",))["C00"]
            if v == "S00":
                graph[v]["matrix_source"] = summarize(diagnostics[key], train)
                graph[v]["matrix_target"] = summarize(diagnostics[key], target)
    return data, graph
