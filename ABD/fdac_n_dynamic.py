"""Numerical N08–N12, N14 and N15 for the frozen STRICT22 V06 readout."""

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from fdac_mg import LAGS, LAG_WEIGHTS
from fdac_supplement_d import FCE_DIM, dynamic_edges, reverse_static
from fdac_v50 import prepare_features
from v45_models import skew, sym


UPPER = np.triu_indices(90, 1)
EDGE_COUNT = len(UPPER[0])
BRANCHES = ("raw", "norm", "graph")
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-6
SOURCE_BATCH = 64
MASK_FRACTION = 0.10
RANDOM_REPEATS = 24


def _parity(value, reference):
    value = np.asarray(value, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    error = np.abs(value - reference)
    scale = np.abs(reference)
    near_zero = scale < ABSOLUTE_TOLERANCE / RELATIVE_TOLERANCE
    relative_error = error[~near_zero] / scale[~near_zero]
    limit = np.maximum(ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE * scale)
    reference_norm = float(np.linalg.norm(reference.ravel()))
    return {
        "max_absolute_error": float(np.max(error, initial=0)),
        "max_near_zero_absolute_error": float(np.max(error[near_zero], initial=0)),
        "max_relative_error_outside_absolute_region": float(np.max(relative_error, initial=0)),
        "relative_l2_error": float(np.linalg.norm(error.ravel()) / reference_norm)
        if reference_norm > ABSOLUTE_TOLERANCE else None,
        "checked_count": int(error.size),
        "failed_count": int(np.count_nonzero((error > limit) | ~np.isfinite(error))),
    }


def _embed(coefficient, symmetric):
    """Expand upper coordinates to the Frobenius dual with off-diagonals halved."""
    dual = np.zeros((90, 90), dtype=np.float64)
    i, j = UPPER
    dual[i, j] = coefficient / 2
    dual[j, i] = coefficient / 2 if symmetric else -coefficient / 2
    return dual


def _whitener(corr):
    values, basis = np.linalg.eigh(corr.astype(np.float64))
    return (basis * values.clip(1e-5)[:, None, :] ** -0.5) @ basis.swapaxes(-1, -2)


def _pulled_coefficients(corr, duals, graph_adjoint):
    white = _whitener(corr)
    norm = white @ duals[1] @ white
    graph = white @ graph_adjoint @ white
    return white, norm, graph


def _fold_readout(fit, features, beta, reverse_features):
    """Rebuild fitted and reversed design blocks with the frozen source scalers."""
    ctx = fit.ctx
    source = dynamic_edges(fit, features, ctx.tr)
    target = dynamic_edges(fit, features, ctx.va)
    reverse = dynamic_edges(fit, reverse_features, np.arange(len(ctx.va)))
    forward_values = []
    reverse_values = []
    physical_coefficients = []
    centers = []
    for index, ((_, values, weight), training, reversed_edges) in enumerate(zip(
        fit.dynamic(True, "triple"), source, reverse,
    )):
        start = FCE_DIM + index * EDGE_COUNT
        coefficient = beta[start:start + EDGE_COUNT]
        scale = StandardScaler().fit(training)
        forward_values.append((weight * values) @ coefficient)
        reverse_values.append((scale.transform(reversed_edges).astype(np.float32) * weight) @ coefficient)
        physical = weight * coefficient / scale.scale_
        physical_coefficients.append(physical)
        centers.append(float(-scale.mean_ @ physical))
    return source, target, forward_values, reverse_values, tuple(physical_coefficients), centers


def _actual_lags(bold):
    """Compute the archive's lag convention independently in double precision."""
    x = np.asarray(bold, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    x = x / x.std(axis=-1, keepdims=True).clip(1e-8)
    return tuple(
        skew(x[:, :, lag:] @ x[:, :, :-lag].swapaxes(-1, -2) / (x.shape[-1] - lag))
        for lag in LAGS
    )


def _analytic_contributions(corr, bold, duals, graph, graph_adjoint):
    """Return pullbacks and independent branch scores in the original ROI coordinates."""
    i, j = UPPER
    white, norm, graph_weight = _pulled_coefficients(corr, duals, graph_adjoint)
    lags = _actual_lags(bold)
    mixed = sum(weight * lag for weight, lag in zip(LAG_WEIGHTS, lags))
    omega = skew(white @ mixed @ white)
    commutator = sym(graph @ omega - omega @ graph)
    effective = duals[0] + norm + graph_weight

    direct = tuple(
        np.einsum("ij,nij->n", dual, matrix)
        for dual, matrix in zip(duals, (mixed, omega, commutator))
    )
    branches = tuple(
        2 * dual[..., i, j] * mixed[:, i, j] for dual in (duals[0], norm, graph_weight)
    )
    lags = tuple(
        2 * weight * effective[:, i, j] * lag[:, i, j]
        for weight, lag in zip(LAG_WEIGHTS, lags)
    )
    total = 2 * effective[:, i, j] * mixed[:, i, j]
    adjoint = (
        np.einsum("nij,nij->n", effective, mixed),
        np.einsum("ij,nij->n", graph_adjoint, omega),
    )
    return branches, lags, total, effective[:, i, j], direct, adjoint


def _source_edge_ranking(features, ids, duals, graph_adjoint):
    i, j = UPPER
    aggregate = np.zeros(EDGE_COUNT, dtype=np.float64)
    for start in range(0, len(ids), SOURCE_BATCH):
        batch = ids[start:start + SOURCE_BATCH]
        _, norm, graph = _pulled_coefficients(features["corr"][batch], duals, graph_adjoint)
        effective = duals[0] + norm + graph
        mixed = features["multi_raw"][batch][:, i, j]
        aggregate += np.abs(2 * effective[:, i, j] * mixed).sum(axis=0)
    return aggregate / len(ids)


def _haufe(source, source_logits):
    """Estimate Cov(source features, frozen source score) / Var(frozen source score)."""
    centered = source_logits - source_logits.mean()
    variance = float(centered @ centered / len(centered))
    if variance < np.finfo(float).eps:
        return {name: np.full(EDGE_COUNT, np.nan) for name in BRANCHES}, variance
    patterns = {
        name: block.T @ centered / (len(centered) * variance)
        for name, block in zip(BRANCHES, source)
    }
    return patterns, variance


def _mask_connections(contributions, original, source_ranking, target_labels, seed):
    """Delete signed contributions in held-out scores using source-ranked or random edges."""
    count = round(EDGE_COUNT * MASK_FRACTION)
    top_edges = np.argsort(-source_ranking, kind="stable")[:count]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 230315]))
    random_edges = np.stack([
        rng.choice(EDGE_COUNT, count, replace=False) for _ in range(RANDOM_REPEATS)
    ])
    top_deleted = contributions[:, top_edges].sum(axis=1)
    random_deleted = np.column_stack([
        contributions[:, ids].sum(axis=1) for ids in random_edges
    ])
    top = original - top_deleted
    random = original[:, None] - random_deleted
    audit = {
        "kind": "signed contribution-space deletion",
        "ranking": "mean absolute directional contribution on outer source subjects",
        "mask_fraction": MASK_FRACTION,
        "edge_count": count,
        "random_repeats": RANDOM_REPEATS,
        "random_seed_sequence": [int(seed), 230315],
        "matching": "equal ROI-edge count, uniform without replacement within a repeat",
        "mean_absolute_logit_shift_top": float(np.abs(top_deleted).mean()),
        "mean_absolute_logit_shift_random": float(np.abs(random_deleted).mean()),
    }
    if np.unique(target_labels).size == 2:
        base = roc_auc_score(target_labels, original)
        top_auc = roc_auc_score(target_labels, top)
        random_auc = np.array([roc_auc_score(target_labels, column) for column in random.T])
        audit.update(
            auc_forward=float(base),
            auc_top=float(top_auc),
            auc_random_mean=float(random_auc.mean()),
            auc_delta_top_minus_forward=float(top_auc - base),
            auc_delta_top_minus_random_mean=float(top_auc - random_auc.mean()),
        )
    arrays = {
        "source_directional_edge_rank_score": source_ranking.astype(np.float32),
        "masked_top_edge_indices": top_edges,
        "masked_random_edge_indices": random_edges,
        "logit_masked_top": top,
        "logit_masked_random": random,
        "logit_masked_random_mean": random.mean(axis=1),
    }
    return arrays, audit


def dynamic_report(fit, bold, features, labels, beta, original):
    """Audit dynamic contributions with frozen coefficient-replay scores and weights.

    The caller passes an outer SourceFit plus (original, beta) from
    fit_v06_with_coefficients. Target labels are used solely to evaluate masking.
    Per-subject arrays use the target order. Edge columns use np.triu_indices(90, 1).
    Logit and audit calculations retain float64. Per-subject edge data are emitted
    in float32 so binary outputs can retain their full target-level detail.
    """
    ctx = fit.ctx
    beta = np.asarray(beta, dtype=np.float64)
    original = np.asarray(original, dtype=np.float64)
    if fit.stage != "outer" or beta.shape != (FCE_DIM + 3 * EDGE_COUNT + 1,):
        raise ValueError("Dynamic report requires a frozen V06 outer fit and full coefficient vector")
    if original.shape != (len(ctx.va),) or not len(ctx.va):
        raise ValueError("Dynamic report requires one frozen score per target")

    reversed_bold = np.ascontiguousarray(bold[ctx.va, :, ::-1])
    reversed_features = prepare_features(reversed_bold)
    source, target, forward, reverse, physical, centers = _fold_readout(
        fit, features, beta, reversed_features,
    )
    static = fit.static @ beta[:FCE_DIM]
    reversed_static = reverse_static(fit, reversed_features) @ beta[:FCE_DIM]
    bias = float(10 * beta[-1])
    forward_logits = static + sum(forward) + bias
    reverse_logits = reversed_static + sum(reverse) + bias
    source_patterns, variance = _haufe(source, forward_logits[:ctx.n])

    duals = tuple(_embed(c, symmetric=name == "graph") for name, c in zip(BRANCHES, physical))
    graph = fit.graph.astype(np.float64)
    graph_adjoint = graph @ duals[2] - duals[2] @ graph
    branches, lags, total, effective, direct, adjoint = _analytic_contributions(
        features["corr"][ctx.va], bold[ctx.va], duals, graph, graph_adjoint,
    )
    archived_odd = tuple(values @ coefficient for values, coefficient in zip(target, physical))
    mapped_odd = total.sum(axis=1)
    even = static[ctx.n:] + bias + sum(centers)
    score_odd = (original - reverse_logits) / 2
    score_even = (original + reverse_logits) / 2
    ranking = _source_edge_ranking(features, ctx.tr, duals, graph_adjoint)
    mask_arrays, mask_audit = _mask_connections(
        total, original, ranking, np.asarray(labels)[ctx.va], ctx.seed,
    )

    checks = {
        "N08_four_branch_sum": _parity(forward_logits[ctx.n:], original),
        "N09_static_time_reversal": _parity(reversed_static, static[ctx.n:]),
        "N09_even_from_replayed_scores": _parity(even, score_even),
        "N09_odd_from_replayed_scores": _parity(mapped_odd, score_odd),
        "N09_forward_score_from_parity": _parity(even + mapped_odd, original),
        "N09_independent_reverse_score": _parity(even - mapped_odd, reverse_logits),
        "N10_combined_frobenius_adjoint": _parity(adjoint[0], sum(direct)),
        "N10_graph_commutator_adjoint": _parity(adjoint[1], direct[2]),
        "N11_branch_edge_sum": _parity(sum(branches), total),
        "N12_lag_edge_sum": _parity(sum(lags), total),
        "N12_lag_score_sum": _parity(sum(lag.sum(axis=1) for lag in lags), mapped_odd),
    }
    for name, branch, direct_score, fitted_score in zip(BRANCHES, branches, direct, archived_odd):
        checks[f"N11_{name}_frobenius_sum"] = _parity(branch.sum(axis=1), direct_score)
        checks[f"N11_{name}_frozen_feature_sum"] = _parity(branch.sum(axis=1), fitted_score)

    arrays = {
        "subject_index": ctx.va.copy(),
        "edges_total": total.astype(np.float32),
        "effective_directional_coefficients": effective.astype(np.float32),
        "logit_static": static[ctx.n:],
        "logit_bias": np.full(len(ctx.va), bias),
        "logit_even": even,
        "logit_even_from_replayed_scores": score_even,
        "logit_odd": mapped_odd,
        "logit_odd_from_replayed_scores": score_odd,
        "logit_forward": original,
        "logit_forward_reconstructed": forward_logits[ctx.n:],
        "logit_reverse": reverse_logits,
        "logit_reverse_predicted_from_parity": even - mapped_odd,
        **mask_arrays,
    }
    for index, name in enumerate(BRANCHES):
        arrays[f"edges_{name}"] = branches[index].astype(np.float32)
        arrays[f"logit_{name}"] = forward[index][ctx.n:]
        arrays[f"logit_{name}_odd"] = branches[index].sum(axis=1)
        arrays[f"physical_readout_{name}"] = physical[index]
        arrays[f"haufe_{name}"] = source_patterns[name]
    for lag, contribution in zip(LAGS, lags):
        arrays[f"edges_lag{lag}"] = contribution.astype(np.float32)
        arrays[f"logit_lag{lag}"] = contribution.sum(axis=1)
    audit = {
        "n_source": ctx.n,
        "n_target": int(len(ctx.va)),
        "source_graph_sha256": fit.graph_sha,
        "roi_index_base": 0,
        "edge_order": "np.triu_indices(90, 1)",
        "lag_convention": "later row ROI, earlier column ROI, antisymmetric half-difference",
        "lag_frames": list(LAGS),
        "lag_weights": list(LAG_WEIGHTS),
        "relative_tolerance": RELATIVE_TOLERANCE,
        "absolute_tolerance_near_zero": ABSOLUTE_TOLERANCE,
        "parity_checks": checks,
        "all_parity_checks_passed": all(entry["failed_count"] == 0 for entry in checks.values()),
        "centering_by_branch": dict(zip(BRANCHES, centers)),
        "N14_haufe": {
            "outcome": "frozen fitted source logits",
            "source_score_variance": variance,
            "coordinates": "unstandardized source features in each model branch",
            "defined": variance >= np.finfo(float).eps,
        },
        "N15_mask": mask_audit,
    }
    return {"arrays": arrays, "audit": audit}
