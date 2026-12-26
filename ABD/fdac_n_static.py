"""N13. Source-frozen static integrated gradients for the V06 readout."""
from functools import lru_cache
from numbers import Integral
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fdac_mg import STATIC_DIM
from fdac_supplement_d import static_components
from v40_features import D, E, R
from v41_geometry import learned_basis
from v42_models import ANCHOR_AUX


SHRINK_RETAIN = .85
SPECTRAL_FLOOR = 1e-5
NEAR_ZERO = 1e-4
ABSOLUTE_TOLERANCE = 1e-6


def _adjoint_vec(weight, size):
    """Adjoint of sqrt(2)-weighted symmetric vectorization."""
    i, j = np.triu_indices(size)
    scaled = weight / np.where(i == j, 1., np.sqrt(2.))
    result = np.zeros((size, size))
    result[i, j] = scaled
    result[j, i] = scaled
    return result


def _log_spectrum(values):
    return np.log(np.maximum(values, SPECTRAL_FLOOR))


def _log_divided_differences(values, logarithms):
    """Fréchet kernel of the eigenvalue-floored matrix logarithm."""
    a, b = values[..., :, None], values[..., None, :]
    delta = a - b
    average = (a + b) * .5
    both_above = (a > SPECTRAL_FLOOR) & (b > SPECTRAL_FLOOR)
    both_below = (a <= SPECTRAL_FLOOR) & (b <= SPECTRAL_FLOOR)
    near = np.abs(delta) <= 1e-7 * np.maximum(SPECTRAL_FLOOR, np.abs(average))
    derivative = np.zeros_like(delta)
    np.divide(1., average, out=derivative, where=near & both_above)
    np.divide(logarithms[..., :, None] - logarithms[..., None, :], delta,
              out=derivative, where=~both_below & ~(near & both_above))
    return derivative


def _matrix_log(matrix):
    values, basis = np.linalg.eigh(matrix)
    return (basis * _log_spectrum(values)) @ basis.T


@lru_cache(maxsize=16)
def _quadrature(points):
    nodes, weights = leggauss(points)
    return (nodes + 1.) * .5, weights * .5


def _source_readout(fit, beta):
    ctx = fit.ctx
    train = ctx.tr
    basis = learned_basis(ctx.m["Fmat"][train], ctx.y[train], ctx.s[train], fit.spec, ctx.seed)
    source = static_components(ctx.m, train, basis)
    rank = basis.shape[1]
    widths = (D, R * (R + 1) // 2, *((rank * (rank + 1) // 2,) * 4))
    if tuple(x.shape[1] for x in source) != widths or sum(widths) != STATIC_DIM:
        raise ValueError("N13 requires the six frozen V06 static feature blocks")

    offsets = np.cumsum((0, *widths))
    weights = []
    intercept = 0.
    for k, block in enumerate(source):
        scaler = StandardScaler().fit(block)
        scale = 1. / np.sqrt(2.) if k < 2 else ANCHOR_AUX * np.sqrt(D / widths[k]) / 2.
        weight = scale * beta[offsets[k]:offsets[k + 1]] / scaler.scale_
        weights.append(weight)
        intercept -= weight @ scaler.mean_
    matrices = tuple(_adjoint_vec(weight, size)
                     for weight, size in zip(weights[1:], (R, rank, rank, rank, rank)))
    return basis.astype(float), weights[0], matrices, float(intercept)


def _integrated_log_gradient(points, values, rotated_basis, log_weight, projected_weight,
                             nonlinear_weight, gram, projected_direction):
    nodes, weights = _quadrature(points)
    poles = 1. + nodes[:, None] * values
    logarithms = _log_spectrum(poles)
    kernel = _log_divided_differences(poles, logarithms)
    linear_gradient = (weights @ kernel.reshape(points, -1)).reshape(log_weight.shape) * log_weight

    # The full log shares eigenvectors along the entire identity path.
    compact_log = rotated_basis.T @ (logarithms[:, :, None] * rotated_basis)
    tanh = np.tanh(compact_log)
    tanh_gradient = nonlinear_weight * (2. * tanh * (1. - tanh * tanh))
    nonlinear_gradient = rotated_basis @ tanh_gradient @ rotated_basis.T
    kernel *= nonlinear_gradient
    linear_gradient += (weights @ kernel.reshape(points, -1)).reshape(log_weight.shape)

    # Retain the actual W.T @ W at t=0 even when float32 QR leaves a small residual.
    projected_path = gram + nodes[:, None, None] * projected_direction
    poles_p, basis_p = np.linalg.eigh(projected_path)
    projected_kernel = _log_divided_differences(poles_p, _log_spectrum(poles_p))
    basis_p_t = basis_p.swapaxes(-1, -2)
    contracted = basis_p @ (projected_kernel * (basis_p_t @ projected_weight @ basis_p)) @ basis_p_t
    projected_gradient = np.tensordot(weights, contracted, axes=1)
    return linear_gradient, projected_gradient, int(np.count_nonzero(poles <= SPECTRAL_FLOOR)), \
        int(np.count_nonzero(poles_p <= SPECTRAL_FLOOR))


def _audit(errors, previous_changes, expected_difference):
    near = np.abs(expected_difference) <= NEAR_ZERO
    relative = np.abs(errors[~near] / expected_difference[~near])
    median = float(np.median(relative)) if relative.size else None
    p95 = float(np.quantile(relative, .95)) if relative.size else None
    near_max = float(np.max(np.abs(errors[near]))) if np.any(near) else None
    return {
        "signed_error": errors,
        "near_zero_count": int(near.sum()),
        "near_zero_max_absolute_error": near_max,
        "median_relative_error": median,
        "p95_relative_error": p95,
        "max_absolute_error": float(np.max(np.abs(errors))),
        "max_absolute_edge_change": previous_changes,
        "passed": bool((median is None or median < .01) and (p95 is None or p95 < .05)
                       and (near_max is None or near_max <= ABSOLUTE_TOLERANCE)),
    }


@threadpool_limits.wrap(limits=1, user_api="blas")
def static_ig(fit, beta, points=(32, 64, 128)):
    """Map the six static score blocks to signed per-target, undirected ROI edges.

    The result's edge column order is v40_features.E. Only the largest node grid's
    attribution matrix is retained. Each grid has a per-target logit closure
    error and adjacent grids have a per-target maximum absolute edge change.
    All coefficients, basis vectors and standardizers derive from the source fit.
    """
    started = perf_counter()
    points = tuple(points)
    if not points or any(not isinstance(k, Integral) or k < 1 for k in points):
        raise ValueError("N13 quadrature sizes must be positive integers")
    points = tuple(sorted(set(int(k) for k in points)))
    beta = np.asarray(beta, dtype=float)
    if (fit.static.shape[1] != STATIC_DIM or fit.spec.family != "generic"
            or beta.ndim != 1 or len(beta) < STATIC_DIM):
        raise ValueError("N13 needs a V06 static design and matching fitted coefficients")
    beta = beta[:STATIC_DIM]
    fisher = fit.ctx.m["fc"][fit.ctx.va].astype(float)
    if not len(fisher) or not np.isfinite(beta).all():
        raise ValueError("N13 needs at least one target and finite coefficients")

    basis, fisher_weight, matrices, static_offset = _source_readout(fit, beta)
    log_weight, compact_fisher_weight, projected_weight, compact_log_weight, nonlinear_weight = matrices
    gram = basis.T @ basis
    reference_logit = static_offset + np.sum(projected_weight * _matrix_log(gram))
    fisher_gradient = fisher_weight + 2. * (basis @ compact_fisher_weight @ basis.T)[E]
    combined_log_weight = log_weight + basis @ compact_log_weight @ basis.T
    static_logit = fit.static[fit.ctx.n:] @ beta
    expected_difference = static_logit - reference_logit

    edges = np.empty_like(fisher)
    endpoint_logit = np.empty(len(fisher))
    full_min = np.empty(len(fisher))
    projected_min = np.empty(len(fisher))
    counts = np.zeros((len(points), 2), dtype=np.int64)
    errors = np.empty((len(points), len(fisher)))
    changes = np.empty_like(errors)
    changes[0] = np.nan
    identity = np.eye(R)

    for j, fisher_row in enumerate(fisher):
        raw_edges = np.tanh(fisher_row)
        direction = np.zeros_like(identity)
        direction[E] = SHRINK_RETAIN * raw_edges
        direction[E[::-1]] = direction[E]
        values, vectors = np.linalg.eigh(direction)
        rotated_basis = vectors.T @ basis
        projected_direction = basis.T @ direction @ basis
        endpoint_values = 1. + values
        projected_endpoint = gram + projected_direction
        full_min[j] = min(1., endpoint_values.min())
        projected_min[j] = min(np.linalg.eigvalsh(gram).min(), np.linalg.eigvalsh(projected_endpoint).min())

        rotated_weight = vectors.T @ combined_log_weight @ vectors
        endpoint_log = _log_spectrum(endpoint_values)
        endpoint_compact = rotated_basis.T @ (endpoint_log[:, None] * rotated_basis)
        fisher_edges = fisher_row * fisher_gradient
        endpoint_logit[j] = (static_offset + fisher_edges.sum()
                             + np.diag(rotated_weight) @ endpoint_log
                             + np.sum(projected_weight * _matrix_log(projected_endpoint))
                             + np.sum(nonlinear_weight * np.tanh(endpoint_compact) ** 2))

        previous = None
        for k, nodes in enumerate(points):
            gradient, projected_gradient, full_count, projected_count = _integrated_log_gradient(
                nodes, values, rotated_basis, rotated_weight, projected_weight,
                nonlinear_weight, gram, projected_direction)
            edge_gradient = vectors @ gradient @ vectors.T + basis @ projected_gradient @ basis.T
            contribution = fisher_edges + direction[E] * (edge_gradient[E] + edge_gradient[E[::-1]])
            errors[k, j] = contribution.sum() - expected_difference[j]
            counts[k] += (full_count, projected_count)
            if previous is not None:
                changes[k, j] = np.max(np.abs(contribution - previous))
            previous = contribution
        edges[j] = contribution

    audit = {}
    for k, nodes in enumerate(points):
        audit[nodes] = _audit(errors[k], None if k == 0 else changes[k], expected_difference)
        audit[nodes].update({"full_floored_eigenvalues": int(counts[k, 0]),
                             "projected_floored_eigenvalues": int(counts[k, 1])})

    return {
        "edges": edges, "reference_logit": float(reference_logit), "static_logit": static_logit,
        "expected_difference": expected_difference, "audit": audit,
        "analytic_endpoint_logit": endpoint_logit,
        "max_absolute_endpoint_drift": float(np.max(np.abs(endpoint_logit - static_logit))),
        "full_minimum_path_eigenvalue": full_min,
        "projected_minimum_path_eigenvalue": projected_min,
        "near_zero_threshold": NEAR_ZERO, "absolute_tolerance": ABSOLUTE_TOLERANCE,
        "seconds": perf_counter() - started,
    }
