"""FDAC A–C supplement using the frozen V06 representation and fit protocol."""
import numpy as np

from fdac_v50 import RECIPES, SourceFit, prepare_features
from v40_features import spectral, vec
from v40_models import apply_cal, calibrate
from v41_geometry import order_blocks
from v42_models import scale
from v45_models import skew, sym, upper
from v46_models import strict_splits
from v46_solver import score as logistic_score

REFERENCE = RECIPES["V06"][0]
A = ("A01", "A02-D", "A02-M", "A03-D", "A03-M", "A04-D", "A04-M", "A07")
B = ("B00", "B01", "B02", "B03", "B05", "B06", "B07")
C = tuple(f"C{i:02d}" for i in range(1, 9))
GROUPS = {"A": A, "B": B, "C": C}
REUSED = {"A00": "V06", "A05": "V03", "A06": "V04", "B04": "A01", "C00": "A00"}
DYNAMIC_WEIGHTS = np.array([.3 / np.sqrt(2), .3 / np.sqrt(2), .3])
STATIC_SIZES = (4005, 4095, 36, 36, 36, 36)
STATIC_BUDGETS = np.array([.5, .5 * 4095 / 4005, .09, .09, .09, .09])
B_PARTS = {"B00": (0,), "B01": (1,), "B02": (0, 1), "B03": (2, 3, 4, 5), "B05": (0, 1, 2, 3, 4)}


def contract():
    return {
        "reference": "V06", "groups": GROUPS, "reused": REUSED,
        "dynamic_weights": DYNAMIC_WEIGHTS.tolist(), "dynamic_total_squared_budget": .18,
        "static_sizes": STATIC_SIZES, "static_budgets": STATIC_BUDGETS.tolist(),
        "static_subsets": B_PARTS, "B06_basis_seed_offset": 11, "B07_basis": "top eight of mean source C",
        "uniform_lags": [1, 2, 3], "uniform_weights": [1. / 3] * 3,
        "seed": 42, "inner_folds": 2, "C_ref": .0003,
    }


def prepare(bold, group):
    features = prepare_features(bold)
    if group == "A":
        center = bold - bold.mean(-1, keepdims=True)
        x = center / center.std(-1, keepdims=True).clip(1e-8)
        raw = np.zeros_like(features["multi_raw"])
        for tau in (1, 2, 3):
            lagged = x[:, :, tau:] @ x[:, :, :-tau].swapaxes(-1, -2) / (x.shape[-1] - tau)
            raw += skew(lagged) / 3
        white = spectral(features["corr"], "invsqrt")
        features["uniform_raw"] = raw
        features["uniform_omega"] = skew(white @ raw @ white).astype(np.float32)
    return features


def a_blocks(fit, name):
    args = fit.ctx
    weights = DYNAMIC_WEIGHTS
    keep = (0, 1, 2)
    blocks = [fit.static]
    if name == "A01":
        return blocks, {"dynamic_squared_budget": [0., 0., 0.]}
    if name == "A07":
        raw, norm = [args.m[f"uniform_{tag}"][args.ids] for tag in ("raw", "omega")]
        gd = sym(fit.graph @ norm - norm @ fit.graph)
        blocks.extend(scale(upper(a), args.n, w) for a, w in zip((raw, norm, gd), weights))
    else:
        dropped = int(name[1:3]) - 2
        keep = tuple(k for k in keep if k != dropped)
        weights = weights.copy()
        weights[dropped] = 0
        if name.endswith("-M"):
            weights *= np.sqrt(.18 / (weights @ weights))
        dynamic = fit.dynamic(True, "triple")
        blocks.extend(dynamic[i][1] * weights[i] for i in keep)
    return blocks, {"dynamic_squared_budget": (weights**2).tolist()}


def compact(fit, basis):
    ctx = fit.ctx
    m, ids = ctx.m, ctx.ids
    a, b, *_ = order_blocks(m["corr"][ids], m["Lmat"][ids], basis)
    tensors = (basis.T @ m["Fmat"][ids] @ basis, a, b, np.tanh(b)**2)
    return [scale(vec(x), ctx.n, .3).astype(np.float32) for x in tensors]


def b_blocks(fit, name):
    static = np.split(fit.static, np.cumsum(STATIC_SIZES)[:-1], axis=1)
    budget = STATIC_BUDGETS.copy()
    if name == "B06":
        rng = np.random.default_rng(fit.ctx.seed + 11)
        basis = np.linalg.qr(rng.normal(size=(90, 8)))[0].astype(np.float32)
        return [*static[:2], *compact(fit, basis)], {"static_budget": budget.tolist()}
    if name == "B07":
        eig, basis = np.linalg.eigh(fit.ctx.m["corr"][fit.ctx.tr].mean(axis=0))
        return [*static[:2], *compact(fit, basis[:, -8:])], {"static_budget": budget.tolist(),
                                                         "basis_eigenvalues": eig[-8:].tolist()}
    selected = B_PARTS[name]
    budget.fill(0)
    budget[list(selected)] = STATIC_BUDGETS[list(selected)]
    if name == "B05":
        budget[2:5] = .12
    else:
        budget *= STATIC_BUDGETS.sum() / budget.sum()
    blocks = [static[k] * np.sqrt(budget[k] / STATIC_BUDGETS[k]) for k in selected]
    return blocks, {"static_budget": budget.tolist()}


def train_subset(bold, features, labels, train, target, seed, stage, variants, spectra):
    fit = SourceFit(bold, features, labels, train, target, seed, stage)
    c_ids = tuple(v for v in variants if v.startswith("C"))
    graphs = {}
    if c_ids:
        from fdac_supplement_c import graph_variants
        blocks, metadata = graph_variants(fit, c_ids)
        graphs = {v: (blocks[v], metadata[v]) for v in c_ids}
    result = {}
    reg = REFERENCE.c(len(train), stage)
    for v in variants:
        if v.startswith("A"):
            design, audit = a_blocks(fit, v)
        elif v.startswith("B"):
            design, audit = b_blocks(fit, v)
        else:
            design, audit = graphs[v]
        matrix = np.concatenate(design, axis=1)
        score = logistic_score(fit.base, fit.spec, matrix, reg)
        if not np.isfinite(score).all():
            raise FloatingPointError(f"Nonfinite score for {v}")
        result[v] = score, {**audit, "C_fit": reg, "n_fit": len(train), "stage": stage,
                            "feature_dim": matrix.shape[1], "true_graph_sha": fit.graph_sha}
    graph_report = None
    if c_ids and spectra:
        from fdac_supplement_c import spectral_audit
        graph_report = spectral_audit(fit, ("C00", *c_ids))
    return result, graph_report


def predict_job(bold, features, labels, job, variants):
    train, target = (np.asarray(job[k], dtype=int) for k in ("train", "eval"))
    seed = job["seed"]
    splits = strict_splits(train, labels, seed, 2)
    inner = [train_subset(bold, features, labels, a, b, seed, "inner", variants, False)[0]
             for a, b in splits]
    outer, graphs = train_subset(bold, features, labels, train, target, seed, "outer", variants, True)
    y = np.concatenate([labels[b] for _, b in splits])
    result = {}
    for v, (z, audit) in outer.items():
        cal = calibrate(np.concatenate([x[v][0] for x in inner]), y)
        result[v] = z, apply_cal(z, cal), {
            "site_supervision": False, "calibration": cal.tolist(), "outer": audit,
            "inner_audit": [x[v][1] for x in inner],
            "inner_splits": [{"train": a.tolist(), "eval": b.tolist()} for a, b in splits],
        }
    return result, graphs
