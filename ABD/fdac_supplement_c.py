"""Fixed V06 disease-graph controls and source-only spectral diagnostics."""
from hashlib import sha256

import numpy as np
from scipy.linalg import eigh_tridiagonal
from sklearn.preprocessing import StandardScaler

from fdac_v50 import RECIPES
from v40_features import R
from v41_geometry import site_effects
from v42_models import scale
from v45_models import sym, upper

C_IDS = tuple(f"C{i:02d}" for i in range(9))
GRAPH_SEEDS = {"C03": 4606, "C04": 4609, "C05": 4610, "C06": 4611, "C07": 4607}
ORIGINS = dict(zip(C_IDS, ("true_disease_graph", "duplicate_normalized_lag", "source_mean_fisher_fc",
                            "permuted_source_labels", "roi_permuted_disease_graph", "roi_permuted_disease_graph",
                            "roi_permuted_disease_graph", "synchronized_random_reversal", "absolute_dynamic_features")))
I, J = np.triu_indices(R, 1)
DIM = len(I)
MULTIPLIERS = (.3 / np.sqrt(2), .3 / np.sqrt(2), .3)
SPECTRAL_SEED = 46208
STEPS = 24
PROBES = 4
QUANTILES = (0, 1, 5, 25, 50, 75, 90, 95, 99, 100)


def _digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _graphs(fit, ids):
    ctx = fit.ctx
    unknown = set(ids) - set(C_IDS)
    if unknown:
        raise ValueError(f"Unknown Experiment C models: {sorted(unknown)}")
    source_fc = ctx.m["Fmat"][ctx.tr] if {"C02", "C03"}.intersection(ids) else None
    graphs, metadata = {}, {}
    for name in ids:
        graph = fit.graph
        info = {"variant": ORIGINS[name], "graph_seed": GRAPH_SEEDS.get(name)}
        if name == "C01":
            graph = None
        elif name in {"C02", "C03"}:
            if name == "C02":
                graph = sym(source_fc.mean(axis=0))
            else:
                labels = np.random.default_rng(GRAPH_SEEDS[name]).permutation(ctx.y[ctx.tr])
                graph = site_effects(source_fc, labels, None, aware=False)[0].astype(np.float32)
                info["graph_label_sha256"] = _digest(labels)
                info["graph_label_counts"] = np.bincount(labels, minlength=2).tolist()
            graph = sym(graph)
            np.fill_diagonal(graph, 0)
            graph /= max(float(np.linalg.norm(graph, 2)), 1e-8)
        elif name in {"C04", "C05", "C06"}:
            perm = np.random.default_rng(GRAPH_SEEDS[name]).permutation(R)
            graph = graph[np.ix_(perm, perm)]
            info["roi_permutation"] = perm.tolist()
        graphs[name] = graph
        metadata[name] = info | {"graph_sha": None if graph is None else _digest(graph),
                                 "site_supervision": False, "squared_dynamic_budget": [.045, .045, .09]}
    return graphs, metadata


def _readout(graph, omega):
    return upper(sym(graph @ omega - omega @ graph))


def _cohort_signs(fit):
    return np.random.default_rng(GRAPH_SEEDS["C07"]).choice([-1., 1.], len(fit.ctx.y)).astype(np.float32)


def graph_variants(fit, ids=C_IDS[1:]):
    """Return the requested V06-style block lists and matching control metadata."""
    ids = tuple(ids)
    if not ids:
        return {}, {}
    graphs, metadata = _graphs(fit, ids)
    ctx = fit.ctx
    raw = upper(ctx.m["multi_raw"][ctx.ids])
    omega = ctx.m["multi_omega"][ctx.ids]
    norm = upper(omega)
    if set(ids) - {"C07", "C08"}:
        norm_z = scale(norm, ctx.n)
        common = [fit.static, scale(raw, ctx.n) * MULTIPLIERS[0], norm_z * MULTIPLIERS[1]]
    true_readout = _readout(fit.graph, omega) if {"C00", "C07", "C08"}.intersection(ids) else None
    result = {}
    for name in ids:
        if name in {"C07", "C08"}:
            if name == "C07":
                signs = _cohort_signs(fit)
                metadata[name]["cohort_signs_sha256"] = _digest(signs)
                values = [v * signs[ctx.ids, None] for v in (raw, norm, true_readout)]
            else:
                values = [abs(v) for v in (raw, norm, true_readout)]
            result[name] = [fit.static, *(scale(v, ctx.n) * w for v, w in zip(values, MULTIPLIERS))]
        else:
            if name == "C01":
                graph_z = norm_z
            else:
                values = true_readout if name == "C00" else _readout(graphs[name], omega)
                graph_z = scale(values, ctx.n)
            result[name] = [*common, graph_z * MULTIPLIERS[2]]
    return result, metadata


def standardized_operator(graph, scale_omega, scale_graph):
    """Construct L and Lᵀ in strict upper-triangle Euclidean coordinates."""
    graph = np.asarray(graph, dtype=np.float64)

    def forward(v):
        m = np.zeros((R, R), dtype=np.float64)
        m[I, J] = scale_omega * v
        m[J, I] = -m[I, J]
        return (graph @ m - m @ graph)[I, J] / scale_graph

    def adjoint(v):
        # Symmetric readout lift and skew input lift have equal sqrt(2) norms.
        m = np.zeros((R, R), dtype=np.float64)
        m[I, J] = v / scale_graph
        m[J, I] = m[I, J]
        return (graph @ m - m @ graph)[I, J] * scale_omega

    return forward, adjoint


def _lanczos(apply, initial):
    norm = np.linalg.norm(initial)
    if norm == 0:
        raise ValueError("Lanczos requires a nonzero starting vector")
    q = initial / norm
    vectors = np.empty((min(STEPS, len(q)), len(q)), dtype=np.float64)
    diag, offdiag = [], []
    for k in range(len(vectors)):
        vectors[k] = q
        residual = apply(q).astype(np.float64)
        alpha = q @ residual
        residual -= alpha * q
        if k:
            residual -= offdiag[-1] * vectors[k - 1]
        basis = vectors[:k + 1]
        for _ in range(2):
            residual -= (basis @ residual) @ basis
        beta = np.linalg.norm(residual)
        diag.append(alpha)
        if beta < 1e-12 * (1 + abs(alpha)) or k == len(vectors) - 1:
            break
        offdiag.append(beta)
        q = residual / beta
    nodes, basis = eigh_tridiagonal(diag, offdiag) if offdiag else (np.array(diag), np.ones((1, 1)))
    return np.maximum(nodes, 0.), basis[0] ** 2


def _probe_spectrum(apply, dim):
    rng = np.random.default_rng(SPECTRAL_SEED)
    nodes, weights = zip(*(_lanczos(apply, rng.choice([-1., 1.], dim)) for _ in range(PROBES)))
    return np.concatenate(nodes), np.concatenate(weights) / PROBES


def _quantiles(nodes, weights=None):
    if weights is None:
        result = np.percentile(nodes, QUANTILES)
    else:
        sort = np.argsort(nodes)
        cdf = np.cumsum(weights[sort])
        positions = np.searchsorted(cdf, np.asarray(QUANTILES) * (cdf[-1] / 100))
        result = nodes[sort[positions.clip(max=len(cdf) - 1)]]
    return {f"p{p:02d}": float(v) for p, v in zip(QUANTILES, result)}


def _contrast(standardized, labels):
    return (standardized[labels == 1].mean(axis=0, dtype=np.float64) -
            standardized[labels == 0].mean(axis=0, dtype=np.float64))


def _direction(apply, d, threshold):
    d2 = float(d @ d)
    if not d2:
        return {"source_true_label_contrast_squared_norm": 0., "gain_ratio": None,
                "high_gain_projection_fraction": None}
    nodes, weights = _lanczos(apply, d)
    return {"source_true_label_contrast_squared_norm": d2, "gain_ratio": float(d @ apply(d) / d2),
            "high_gain_projection_fraction": float(np.clip(weights[nodes >= threshold].sum(), 0., 1.))}


def _linear_summary(nodes, weights, upper_norm_bound, c):
    sv = np.sqrt(nodes)
    precision = 1. / (.045 + .09 * nodes)
    return {"operator_singular_values": _quantiles(sv, weights),
            "operator_spectrum_bounds": [0., upper_norm_bound],
            "effective_precision": _quantiles(precision, weights),
            "bce_unit_effective_precision": _quantiles(precision / c, weights),
            "effective_precision_bounds": [1. / (.045 + .09 * upper_norm_bound ** 2), 1. / .045]}


def _empirical_abs(omega, graph_readout, y):
    norm_z = StandardScaler().fit_transform(abs(omega))
    graph_z = StandardScaler().fit_transform(abs(graph_readout))
    design = np.ascontiguousarray(np.concatenate([norm_z * MULTIPLIERS[1], graph_z * MULTIPLIERS[2]], axis=1),
                                  dtype=np.float32)

    def covariance(v):
        return (design.T @ (design @ v.astype(np.float32))) / len(design)

    nodes, weights = _probe_spectrum(covariance, design.shape[1])
    quantiles = _quantiles(nodes, weights)
    d = _contrast(design, y)
    return {"design": "source-standardized absolute Norm and DGDI with V06 multipliers",
            "covariance_eigenvalues": quantiles, "feature_count": design.shape[1],
            "source_n": len(design), "centered_rank_upper_bound": min(len(design) - 1, design.shape[1]),
            "matvec_dtype": "float32", "direction_in_empirical_covariance": _direction(covariance, d, quantiles["p90"])}


def spectral_audit(fit, ids=C_IDS):
    """Summarize each model's outer-source graph operator, precision and true-label direction."""
    ids = tuple(ids)
    if not ids:
        return {}
    graphs, metadata = _graphs(fit, ids)
    ctx = fit.ctx
    y = ctx.y[ctx.tr]
    omega = ctx.m["multi_omega"][ctx.tr]
    norm = upper(omega)
    c = RECIPES["V06"][0].c(ctx.n, fit.stage)
    eigen_true = np.linalg.eigvalsh(fit.graph.astype(np.float64))
    info = {"source_n": ctx.n, "C_fit": c, "edge_coordinates": DIM,
            "spectrum_estimator": "Gauss quadrature from fully reorthogonalized Lanczos",
            "probe_distribution": "Rademacher", "probe_count": PROBES, "steps_max": STEPS,
            "probe_seed": SPECTRAL_SEED, "high_gain_cutoff": "estimated p90 of eigenvalues of L^T L"}
    results = {}
    for name in ids:
        row = info | metadata[name]
        graph = graphs[name]
        if name == "C01":
            d = _contrast(StandardScaler().fit_transform(norm), y)
            row.update(_linear_summary(np.ones(1), None, 1., c))
            row.update(operator="identity", graph_eigenvalues=None, operator_spectrum_bounds=[1., 1.],
                       effective_precision_bounds=[1. / .135, 1. / .135],
                       direction=_direction(lambda v: v, d, 1.))
        else:
            eigen = np.linalg.eigvalsh(graph.astype(np.float64))
            row.update(graph_eigenvalues=eigen.tolist(), graph_spectral_norm=float(max(abs(eigen))),
                       frobenius_commutator_singular_values=_quantiles(abs(eigen[I] - eigen[J])))
            if name in {"C04", "C05", "C06"}:
                row["roi_permutation_spectrum_error"] = float(max(abs(eigen - eigen_true)))
            j = _readout(graph, omega)
            nc = norm
            if name == "C07":
                signs = _cohort_signs(fit)
                row["cohort_signs_sha256"] = _digest(signs)
                nc = norm * signs[ctx.tr, None]
                j *= signs[ctx.tr, None]
            sx = StandardScaler().fit(nc)
            sy = StandardScaler().fit(j)
            forward, adjoint = standardized_operator(graph, sx.scale_, sy.scale_)

            def gram(v):
                return adjoint(forward(v))

            rng = np.random.default_rng(SPECTRAL_SEED + 1)
            a, b = rng.standard_normal((2, DIM))
            lhs, rhs = forward(a) @ b, a @ adjoint(b)
            discrepancy = abs(lhs - rhs) / max(1., abs(lhs), abs(rhs))
            ox = (nc[:4].astype(np.float64) - sx.mean_) / sx.scale_
            jy = (j[:4].astype(np.float64) - sy.mean_) / sy.scale_
            map_error = float(np.max(abs(np.stack([forward(v) for v in ox]) - jy)))
            if discrepancy > 1e-10 or map_error > 1e-4:
                raise FloatingPointError(f"{name} graph mapping failed numerical verification")
            nodes, weights = _probe_spectrum(gram, DIM)
            norm_bound = float((eigen[-1] - eigen[0]) * max(sx.scale_) / min(sy.scale_))
            row.update(operator="standardized_offdiagonal_commutator", adjoint_relative_error=float(discrepancy),
                       verified_standardized_forward_max_abs_error=map_error)
            if name == "C08":
                row["pre_absolute_operator_singular_values"] = _quantiles(np.sqrt(nodes), weights)
                row["pre_absolute_operator_spectrum_bounds"] = [0., norm_bound]
                row["operator"] = "nonlinear_absolute_path"
                row["effective_precision"] = None
                row["high_gain_cutoff"] = "estimated p90 of the transformed weighted feature covariance"
                row["empirical_absolute_feature_spectrum"] = _empirical_abs(nc, j, y)
            else:
                row.update(_linear_summary(nodes, weights, norm_bound, c))
                d = _contrast(sx.transform(nc), y)
                row["direction"] = _direction(gram, d, _quantiles(nodes, weights)["p90"])
        results[name] = row
    return results
