"""Exact Huang--Wand transport through incumbent-centered Gaussian data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from .diagnostics import bulk_ess
from .factor_graph import GraphLikelihoodCost
from .graph_kernel import (
    GraphState,
    _score_panel,
    _unpack_covariance,
    _validate_rngs,
    _validate_state,
)
from .model import frozen


@dataclass(frozen=True, slots=True)
class SurrogateScaleStats:
    name: str
    coordinates: np.ndarray
    accepted: np.ndarray
    squared_log_scale_jump: np.ndarray
    cost: GraphLikelihoodCost
    cheap_evaluations: int = 0


def scale_selection_probabilities(log_scales):
    """Allocate scalar moves using discarded warmup; freeze before retention.

    Inverse rank bulk ESS favors slowly explored scale coordinates, with a
    twenty-percent uniform component. This is an allocation heuristic, not a
    convergence certificate or a state-dependent retained-sampling rule.
    """
    values = np.asarray(log_scales, dtype=float)
    if values.ndim != 3 or values.shape[-1] == 0 or not np.all(np.isfinite(values)):
        raise ValueError(
            "log scales must be finite with shape (chains, draws, dimension)"
        )
    chains, draws, dimension = values.shape
    if chains < 2 or draws < 6:
        return frozen(np.full(dimension, 1.0 / dimension))
    inverse_ess = 1.0 / np.maximum(bulk_ess(values), 1.0)
    return frozen(0.2 / dimension + 0.8 * inverse_ess / inverse_ess.sum())


def _validate_scale_probabilities(probabilities, dimension):
    if probabilities is None:
        return None
    values = np.asarray(probabilities, dtype=float)
    if (
        values.shape != (dimension,)
        or not np.all(np.isfinite(values))
        or np.any(values <= 0.0)
        or not np.isclose(values.sum(), 1.0, rtol=1e-12, atol=1e-12)
    ):
        raise ValueError("scale probabilities must be positive, finite, and sum to one")
    return values


def _level_geometry(compiled, term, guide):
    """Cache one fixed PSD matrix and matching noise factor per term level."""
    key = (compiled, "surrogate_scale", term.index)
    if key not in guide._blocks:
        matrices = np.stack(
            [
                guide._geometry(
                    (compiled, "term", term.index, level),
                    term.design[factors],
                    factors,
                )[1]
                for level, factors in enumerate(term.level_factors)
            ]
        )
        eigenvalues, vectors = np.linalg.eigh(
            0.5 * (matrices + matrices.swapaxes(-1, -2))
        )
        noise = vectors * np.sqrt(np.maximum(eigenvalues, 0.0))[:, None, :]
        # Use the same PSD geometry for both the auxiliary draw and Q=P+H.
        matrices = noise @ noise.swapaxes(-1, -2)
        matrices.setflags(write=False)
        noise.setflags(write=False)
        guide._blocks[key] = matrices, noise
    return guide._blocks[key]


def _gaussian_conditional(natural, curvature, factor):
    """Cache precision factor, mean and determinants for the Gaussian data law."""
    precision = cho_solve((factor, True), np.eye(natural.shape[1]), check_finite=False)
    q = np.linalg.cholesky(precision[None] + curvature)
    mean = np.linalg.solve(q.swapaxes(-1, -2), np.linalg.solve(q, natural[..., None]))[
        ..., 0
    ]
    log_p = -2.0 * np.log(np.diag(factor)).sum()
    log_q = 2.0 * np.log(np.diagonal(q, axis1=-2, axis2=-1)).sum()
    return q, mean, float(log_p), float(log_q)


def _conditioned_effects(current, old, new):
    """Retain the initial standardized Gaussian residual during reconstruction."""
    residual = old[0].swapaxes(-1, -2) @ (current - old[1])[..., None]
    return new[1] + np.linalg.solve(new[0].swapaxes(-1, -2), residual)[..., 0]


@dataclass(frozen=True, slots=True)
class _ScalarReference:
    q: np.ndarray
    v: np.ndarray
    y: np.ndarray
    log_calibration: float
    log_prior_scale: float
    prior_power: float

    def __call__(self, log_scale):
        """Conditional HW prior times the held Gaussian-data marginal."""
        log_ratio = log_scale - self.log_calibration
        # Per-level zero columns give constant marginals, even at extreme scales.
        changing = np.any(self.v != 0.0, axis=1)
        shift = np.where(changing, max(0.0, log_ratio), 0.0)
        w = self.q * np.exp(-shift[:, None]) + self.v * np.exp(
            np.where(changing, log_ratio - shift, 0.0)[:, None]
        )
        norm = np.hypot.reduce(w, axis=1)
        direction = np.divide(
            w, norm[:, None], out=np.zeros_like(w), where=norm[:, None] > 0
        )
        with np.errstate(divide="ignore"):
            log_determinant = np.logaddexp(0.0, 2.0 * (np.log(norm) + shift))
        parallel = np.einsum("li,li->l", self.y, direction)
        residual = self.y - parallel[:, None] * direction
        residual_norm = np.hypot.reduce(residual, axis=1)
        damped_parallel = parallel * np.exp(-0.5 * log_determinant)
        quadratic = residual_norm**2 + damped_parallel**2
        return float(
            log_scale
            - self.prior_power
            * np.logaddexp(0.0, 2.0 * log_scale - self.log_prior_scale)
            - 0.5 * np.sum(log_determinant + quadratic)
        )


def _scalar_reference(
    noise, observation, factor, correlation_factor, coordinate, calibration, degrees
):
    """Whiten a fixed positive rank-one Gaussian covariance decomposition."""
    dimension = factor.shape[0]
    basis = np.eye(dimension)[:, coordinate]
    row = correlation_factor[coordinate]
    row_norm = np.hypot.reduce(row)
    unit = row / row_norm
    householder = unit + basis
    householder /= np.hypot.reduce(householder)
    perpendicular = (np.eye(dimension) - 2.0 * np.outer(householder, householder))[
        :, np.arange(dimension) != coordinate
    ]
    without = factor.copy()
    without[coordinate] = 0.0
    product = noise.swapaxes(-1, -2) @ without
    projected = product @ perpendicular
    base = np.linalg.cholesky(
        np.eye(noise.shape[-1])[None] + projected @ projected.swapaxes(-1, -2)
    )
    q = product @ unit
    v = calibration * row_norm * noise[:, coordinate, :]
    whitened = np.linalg.solve(base, np.stack((q, v, observation), axis=-1))
    inverse_column = solve_triangular(
        correlation_factor, basis, lower=True, check_finite=False
    )
    log_calibration = float(np.log(calibration))
    reference = _ScalarReference(
        whitened[..., 0],
        whitened[..., 1],
        whitened[..., 2],
        log_calibration,
        float(
            np.log(degrees)
            + 2.0 * np.log(np.hypot.reduce(inverse_column))
            + 2.0 * log_calibration
        ),
        0.5 * (degrees + dimension),
    )
    if not np.all(np.isfinite(whitened)) or not np.isfinite(reference.log_prior_scale):
        raise FloatingPointError("surrogate scalar reference is non-finite")
    return reference


def _slice_scale(rng, current, reference):
    """One reversible width-one, m=32 slice move; count every cheap F call."""
    evaluations = 0

    def value(position):
        nonlocal evaluations
        evaluations += 1
        result = reference(position)
        if np.isnan(result) or result == np.inf:
            raise FloatingPointError("surrogate scalar density is invalid")
        return result

    initial = value(current)
    if not np.isfinite(initial):
        raise FloatingPointError("incumbent surrogate scalar density is non-finite")
    height = initial - rng.exponential()
    left = current - rng.random()
    right = left + 1.0
    left_budget = int(rng.integers(32))
    right_budget = 31 - left_budget
    while left_budget > 0 and value(left) > height:
        left -= 1.0
        left_budget -= 1
    while right_budget > 0 and value(right) > height:
        right += 1.0
        right_budget -= 1
    while True:
        candidate = rng.uniform(left, right)
        if value(candidate) >= height:
            return candidate, evaluations
        if candidate < current:
            left = candidate
        else:
            right = candidate


def surrogate_scale_update(
    compiled,
    scorer,
    state,
    rngs,
    term,
    *,
    guide,
    stage="production",
    executor=None,
    probabilities=None,
):
    """Refresh one scale using frozen curvature and one paid incident-factor pass.

    Draw y_i=N_i'u_i+xi_i, with H_i=N_i N_i' and standard Gaussian xi_i.
    Under the live prior, Q_i=P+H_i and m_i=Q_i^-1 N_i y_i. One width-one,
    m=32 scalar slice transition targets the conditional Huang--Wand prior
    times the marginal Gaussian density of y. Retain z_i=chol(Q_i)'(u_i-m_i)
    when reconstructing effects at its endpoint. Reversibility of that cheap
    slice cancels the prior, marginal and transport terms: the final ratio is
    only the true likelihood difference. Neither guide gradients nor anchors
    are used. Shrinkage is uncapped; non-finite setup/transport raises before
    the paid endpoint, as in the existing transport helpers.
    Optional scalar-selection probabilities must be fixed during retention.
    """
    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a nonempty string")
    if guide.precisions.shape != (
        compiled.factor_count,
        compiled.response_dimension,
        compiled.response_dimension,
    ):
        raise ValueError("quadratic guide does not match the compiled graph")
    item = compiled._term(term)
    probabilities = _validate_scale_probabilities(probabilities, item.dimension)
    curvature, noise = _level_geometry(compiled, item, guide)
    before = scorer.cost
    current = compiled.effect_view(state.effect_values, item)
    candidate = np.empty_like(current)
    covariance = state.covariance_parameters.copy()
    coordinates = np.empty(len(generators), dtype=np.int64)
    squared_jumps = np.empty(len(generators))
    cheap_evaluations = 0
    for chain, rng in enumerate(generators):
        observation = np.einsum("lji,lj->li", noise, current[chain]) + rng.normal(
            size=(current.shape[1], noise.shape[-1])
        )
        natural = np.einsum("lij,lj->li", noise, observation)
        packed = state.covariance_parameters[chain, item.covariance_slice]
        old_factor = _unpack_covariance(packed, item.dimension)
        coordinate = int(
            rng.integers(item.dimension)
            if probabilities is None
            else rng.choice(item.dimension, p=probabilities)
        )
        scales = np.exp(packed[: item.dimension])
        correlation_factor = old_factor / scales[:, None]
        reference = _scalar_reference(
            noise,
            observation,
            old_factor,
            correlation_factor,
            coordinate,
            item.huang_wand_scale[coordinate],
            item.huang_wand_df,
        )
        log_scale, evaluations = _slice_scale(rng, packed[coordinate], reference)
        cheap_evaluations += evaluations
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            new_scale = np.exp(log_scale)
        if not np.isfinite(log_scale) or not np.isfinite(new_scale) or new_scale <= 0.0:
            raise FloatingPointError("surrogate conditional scale draw is invalid")
        proposed_packed = packed.copy()
        proposed_packed[coordinate] = log_scale
        new_factor = _unpack_covariance(proposed_packed, item.dimension)
        squared_jumps[chain] = (log_scale - packed[coordinate]) ** 2
        coordinates[chain] = coordinate
        candidate[chain] = _conditioned_effects(
            current[chain],
            _gaussian_conditional(natural, curvature, old_factor),
            _gaussian_conditional(natural, curvature, new_factor),
        )
        covariance[chain, item.covariance_slice] = proposed_packed
    if not np.all(np.isfinite(candidate)):
        raise FloatingPointError("surrogate scale transport is non-finite")

    factors, delta = compiled.term_delta(item, candidate - current)
    predictors = state.predictors[:, factors] + delta
    logs = _score_panel(
        scorer,
        factors,
        predictors,
        kernel=f"surrogate_scale:{item.name}",
        stage=stage,
        executor=executor,
    )
    observer = getattr(scorer, "proposal_observer", None)
    if observer is not None:
        observer(
            factors, state.predictors[:, factors], predictors,
            state.factor_log_likelihood[:, factors], logs,
        )
    ratio = np.sum(logs - state.factor_log_likelihood[:, factors], axis=1)
    accepted = np.asarray(
        [
            np.log(rng.random()) < min(0.0, ratio[chain])
            for chain, rng in enumerate(generators)
        ]
    )
    effects = state.effect_values.copy()
    effects[:, item.effect_slice] = np.where(
        accepted[:, None, None], candidate, current
    ).reshape(len(generators), -1)
    covariance = np.where(accepted[:, None], covariance, state.covariance_parameters)
    all_predictors = state.predictors.copy()
    all_logs = state.factor_log_likelihood.copy()
    all_predictors[:, factors] = np.where(
        accepted[:, None, None], predictors, state.predictors[:, factors]
    )
    all_logs[:, factors] = np.where(
        accepted[:, None], logs, state.factor_log_likelihood[:, factors]
    )
    output = GraphState._from_owned(
        state.fixed_values, effects, covariance, all_predictors, all_logs
    )
    return output, SurrogateScaleStats(
        item.name,
        coordinates,
        accepted,
        np.where(accepted, squared_jumps, 0.0),
        scorer.cost - before,
        cheap_evaluations,
    )
