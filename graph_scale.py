"""Exact noncentered Huang--Wand scale moves with one paid factor pass."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from framework.diagnostics import bulk_ess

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
class NoncenteredScaleStats:
    name: str
    coordinates: np.ndarray
    accepted: np.ndarray
    squared_log_scale_jump: np.ndarray
    cost: GraphLikelihoodCost

    def __post_init__(self):
        for name, dtype in (("coordinates", np.int64), ("accepted", bool)):
            value = np.array(getattr(self, name), dtype=dtype, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "squared_log_scale_jump", frozen(self.squared_log_scale_jump)
        )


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


def noncentered_scale_update(
    compiled,
    scorer,
    state,
    rngs,
    term,
    *,
    stage="production",
    executor=None,
    probabilities=None,
):
    """Refresh one marginal scale per chain with fixed selection weights.

    At fixed R, tau_j**2 / (nu * inv(R)[j,j] * A_j**2) has the exact
    BetaPrime(1/2, (nu+d-1)/2) conditional prior. Rescaling every u[g,j]
    preserves u[g,j]/tau_j; the Gaussian density and rescaling Jacobian cancel.
    The prior-independent proposal therefore needs only the true likelihood
    ratio. Coordinate selection is state independent and cancels in reverse.
    Optional probabilities must remain frozen during retained sampling; None
    preserves uniform selection and its original random-number sequence.
    """
    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a nonempty string")
    item = compiled._term(term)
    probabilities = _validate_scale_probabilities(probabilities, item.dimension)
    before = scorer.cost
    current = compiled.effect_view(state.effect_values, item)
    candidate = np.array(current, copy=True)
    covariance = state.covariance_parameters.copy()
    coordinates = np.empty(len(generators), dtype=np.int64)
    log_jumps = np.empty(len(generators))
    for chain, rng in enumerate(generators):
        coordinate = int(
            rng.integers(item.dimension)
            if probabilities is None
            else rng.choice(item.dimension, p=probabilities)
        )
        coordinates[chain] = coordinate
        packed = state.covariance_parameters[chain, item.covariance_slice]
        cholesky = _unpack_covariance(packed, item.dimension)
        scale = np.exp(packed[: item.dimension])
        correlation_cholesky = cholesky / scale[:, None]
        inverse_column = solve_triangular(
            correlation_cholesky,
            np.eye(item.dimension)[:, coordinate],
            lower=True,
            check_finite=False,
        )
        inverse_diagonal = float(inverse_column @ inverse_column)
        numerator = rng.gamma(0.5)
        denominator = rng.gamma(0.5 * (item.huang_wand_df + item.dimension - 1.0))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            log_scale = 0.5 * (
                np.log(item.huang_wand_df)
                + np.log(inverse_diagonal)
                + 2.0 * np.log(item.huang_wand_scale[coordinate])
                + np.log(numerator)
                - np.log(denominator)
            )
            new_scale = np.exp(log_scale)
            candidate[chain, :, coordinate] = (
                current[chain, :, coordinate] / scale[coordinate] * new_scale
            )
        if not np.isfinite(log_scale) or not np.isfinite(new_scale) or new_scale <= 0.0:
            raise FloatingPointError("noncentered conditional scale draw is invalid")
        covariance[chain, item.covariance_slice.start + coordinate] = log_scale
        log_jumps[chain] = log_scale - packed[coordinate]
    if not np.all(np.isfinite(candidate)):
        raise FloatingPointError("noncentered effect rescaling is invalid")

    factors, delta = compiled.term_delta(item, candidate - current)
    predictors = state.predictors[:, factors] + delta
    logs = _score_panel(
        scorer,
        factors,
        predictors,
        kernel=f"noncentered_scale:{item.name}",
        stage=stage,
        executor=executor,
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
    return output, NoncenteredScaleStats(
        item.name,
        coordinates,
        accepted,
        np.where(accepted, log_jumps**2, 0.0),
        scorer.cost - before,
    )
