"""Exact structural updates for certified additive factor-graph identities.

These kernels move only along coordinates whose predictor algebra has already
been checked by :func:`LMM.factor_graph.compile_factor_graph`.  Centered and
invariant-shift updates therefore require no likelihood calls.  A strict nested
route pays only for its leaf wave and then redraws the internal Gaussian tree
conditional on the updated leaf predictors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from .factor_graph import (
    CompiledCenteredAssociation,
    CompiledFactorGraph,
    CompiledInvariantShift,
    GraphLikelihoodCost,
)
from .graph_kernel import (
    GraphState,
    _unpack_covariance,
    _validate_rngs,
    _validate_state,
)
from .model import Array


def _frozen_scalar_array(values: Array) -> Array:
    result = np.array(values, dtype=float, copy=True)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError("structural update statistics must be finite vectors")
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class CenteredAssociationStats:
    """Movement and zero-likelihood cost for one centered Gibbs update."""

    name: str
    fixed_squared_jump: Array
    effect_squared_jump: Array
    maximum_predictor_error: float
    cost: GraphLikelihoodCost = field(default_factory=GraphLikelihoodCost.zero)

    def __post_init__(self) -> None:
        fixed = _frozen_scalar_array(self.fixed_squared_jump)
        effects = _frozen_scalar_array(self.effect_squared_jump)
        if fixed.shape != effects.shape:
            raise ValueError("centered update statistics disagree on chain count")
        error = float(self.maximum_predictor_error)
        if not np.isfinite(error) or error < 0.0:
            raise ValueError("maximum_predictor_error must be finite and nonnegative")
        if self.cost != GraphLikelihoodCost.zero():
            raise ValueError("a centered association update must have zero cost")
        object.__setattr__(self, "fixed_squared_jump", fixed)
        object.__setattr__(self, "effect_squared_jump", effects)
        object.__setattr__(self, "maximum_predictor_error", error)


@dataclass(frozen=True, slots=True)
class InvariantShiftStats:
    """Realized line shifts and zero-likelihood cost."""

    name: str
    shift: Array
    effect_squared_jump: Array
    maximum_predictor_error: float
    cost: GraphLikelihoodCost = field(default_factory=GraphLikelihoodCost.zero)

    def __post_init__(self) -> None:
        shift = _frozen_scalar_array(self.shift)
        effects = _frozen_scalar_array(self.effect_squared_jump)
        if shift.shape != effects.shape:
            raise ValueError("invariant-shift statistics disagree on chain count")
        error = float(self.maximum_predictor_error)
        if not np.isfinite(error) or error < 0.0:
            raise ValueError("maximum_predictor_error must be finite and nonnegative")
        if self.cost != GraphLikelihoodCost.zero():
            raise ValueError("an invariant shift update must have zero cost")
        object.__setattr__(self, "shift", shift)
        object.__setattr__(self, "effect_squared_jump", effects)
        object.__setattr__(self, "maximum_predictor_error", error)


def _resolve(
    values: tuple[object, ...],
    value: str | int | object,
    label: str,
) -> object:
    if value in values:
        return value
    if isinstance(value, str):
        matches = [
            item
            for item in values
            if item.declaration.name == value  # type: ignore[attr-defined]
        ]
        if not matches:
            raise KeyError(f"unknown {label} {value!r}")
        return matches[0]
    if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
        index = int(value)
        if index < 0 or index >= len(values):
            raise IndexError(f"{label} index is out of range")
        return values[index]
    raise TypeError(f"{label} must be its name, index, or compiled declaration")


def _association(
    compiled: CompiledFactorGraph,
    value: str | int | CompiledCenteredAssociation,
) -> CompiledCenteredAssociation:
    return _resolve(compiled.centered_associations, value, "centered association")  # type: ignore[return-value]


def _shift(
    compiled: CompiledFactorGraph,
    value: str | int | CompiledInvariantShift,
) -> CompiledInvariantShift:
    return _resolve(compiled.invariant_shifts, value, "invariant shift")  # type: ignore[return-value]


def _precision(cholesky: Array) -> Array:
    dimension = cholesky.shape[0]
    return cho_solve((cholesky, True), np.eye(dimension), check_finite=False)


def _normal_from_precision(
    rng: np.random.Generator,
    precision: Array,
    natural: Array,
) -> Array:
    lower = np.linalg.cholesky(0.5 * (precision + precision.T))
    return _normal_from_precision_factor(rng, lower, natural)


def _normal_from_precision_factor(
    rng: np.random.Generator,
    lower: Array,
    natural: Array,
) -> Array:
    """Draw from a precision parameterization with a prepared Cholesky."""

    # A tiny conditional pivot relative to its precision diagonal can mean
    # that rounding erased a proper prior direction. Normalize rows first so
    # this test is independent of coefficient units and cannot overflow squares.
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = lower / np.max(np.abs(lower), axis=1)[:, None]
        pivot_ratio = np.diag(normalized) ** 2 / np.sum(normalized**2, axis=1)
    if np.any(~np.isfinite(pivot_ratio)) or np.any(
        pivot_ratio <= 256.0 * np.finfo(float).eps * natural.size
    ):
        raise FloatingPointError(
            "Gaussian structural precision is numerically near-singular"
        )
    mean = cho_solve((lower, True), natural, check_finite=False)
    draw = mean + solve_triangular(
        lower.T,
        rng.normal(size=natural.size),
        lower=False,
        check_finite=False,
    )
    if not np.all(np.isfinite(draw)):
        raise FloatingPointError(
            "Gaussian structural conditional produced non-finite values"
        )
    return draw


def _predictor_error(
    compiled: CompiledFactorGraph,
    fixed: Array,
    effects: Array,
    expected: Array,
) -> float:
    rebuilt = compiled.build_predictors(fixed, effects)
    error = float(np.max(np.abs(rebuilt - expected), initial=0.0))
    scale = float(
        max(
            1.0,
            np.max(np.abs(rebuilt), initial=0.0),
            np.max(np.abs(expected), initial=0.0),
        )
    )
    if error > 256.0 * np.finfo(float).eps * scale:
        raise RuntimeError(
            "certified structural update changed the likelihood predictor"
        )
    return error


def _mean_squared_jump(candidate: Array, current: Array) -> Array:
    difference = np.asarray(candidate) - np.asarray(current)
    return np.mean(np.square(difference).reshape(difference.shape[0], -1), axis=1)


def centered_association_update(
    compiled: CompiledFactorGraph,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    association: str | int | CompiledCenteredAssociation,
) -> tuple[GraphState, CenteredAssociationStats]:
    """Redraw an associated fixed block while its centered effects stay fixed.

    For ``alpha_g = H_g beta + u_g``, the compiler has certified ``X_f = Z_f H_g``.
    Sampling ``beta | alpha, Sigma`` and recovering ``u`` therefore changes
    only Gaussian-prior coordinates and leaves every predictor and cached
    likelihood value unchanged.
    """

    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    item = _association(compiled, association)
    block = compiled.fixed_blocks[item.fixed_index]
    term = compiled.terms[item.term_index]
    mapping = np.asarray(item.declaration.coefficient_map)
    current_fixed = np.asarray(state.fixed_values[:, block.coefficient_slice])
    current_effects = np.asarray(compiled.effect_view(state.effect_values, term))
    fixed = state.fixed_values.copy()
    effects = state.effect_values.copy()
    new_fixed = np.empty_like(current_fixed)
    new_term = np.empty_like(current_effects)
    prior_precision = _precision(block.prior_cholesky)
    prior_natural = prior_precision @ block.prior_mean

    for chain, rng in enumerate(generators):
        try:
            covariance_cholesky = _unpack_covariance(
                state.covariance_parameters[chain, term.covariance_slice],
                term.dimension,
            )
            covariance_precision = _precision(covariance_cholesky)
            alpha = current_effects[chain] + mapping @ current_fixed[chain]
            if mapping.ndim == 2:
                precision = prior_precision + term.levels * (
                    mapping.T @ covariance_precision @ mapping
                )
                natural = prior_natural + (
                    mapping.T @ covariance_precision @ np.sum(alpha, axis=0)
                )
            else:
                weighted = np.einsum("gdp,de->gpe", mapping, covariance_precision)
                precision = prior_precision + np.einsum(
                    "gpd,gdq->pq", weighted, mapping
                )
                natural = prior_natural + np.einsum("gpd,gd->p", weighted, alpha)
            beta = _normal_from_precision(rng, precision, natural)
            new_fixed[chain] = beta
            new_term[chain] = alpha - mapping @ beta
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            raise FloatingPointError(
                f"centered association {item.declaration.name!r} failed for chain {chain}"
            ) from error

    fixed[:, block.coefficient_slice] = new_fixed
    effects[:, term.effect_slice] = new_term.reshape(new_term.shape[0], -1)
    predictor_error = _predictor_error(compiled, fixed, effects, state.predictors)
    output = GraphState._from_owned(
        fixed,
        effects,
        state.covariance_parameters,
        state.predictors,
        state.factor_log_likelihood,
    )
    return output, CenteredAssociationStats(
        item.declaration.name,
        _mean_squared_jump(new_fixed, current_fixed),
        _mean_squared_jump(new_term, current_effects),
        predictor_error,
    )


def invariant_shift_update(
    compiled: CompiledFactorGraph,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    shift: str | int | CompiledInvariantShift,
) -> tuple[GraphState, InvariantShiftStats]:
    """Sample the exact Gaussian conditional along a certified crossed shift."""

    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    item = _shift(compiled, shift)
    positive = compiled.terms[item.positive_index]
    negative = compiled.terms[item.negative_index]
    positive_direction = np.asarray(item.declaration.positive_direction)
    negative_direction = np.asarray(item.declaration.negative_direction)
    current_positive = np.asarray(compiled.effect_view(state.effect_values, positive))
    current_negative = np.asarray(compiled.effect_view(state.effect_values, negative))
    candidate_positive = np.empty_like(current_positive)
    candidate_negative = np.empty_like(current_negative)
    draws = np.empty(state.fixed_values.shape[0])

    for chain, rng in enumerate(generators):
        try:
            positive_cholesky = _unpack_covariance(
                state.covariance_parameters[chain, positive.covariance_slice],
                positive.dimension,
            )
            negative_cholesky = _unpack_covariance(
                state.covariance_parameters[chain, negative.covariance_slice],
                negative.dimension,
            )
            positive_weight = cho_solve(
                (positive_cholesky, True),
                positive_direction,
                check_finite=False,
            )
            negative_weight = cho_solve(
                (negative_cholesky, True),
                negative_direction,
                check_finite=False,
            )
            precision = float(
                positive.levels * (positive_direction @ positive_weight)
                + negative.levels * (negative_direction @ negative_weight)
            )
            if not np.isfinite(precision) or precision <= 0.0:
                raise FloatingPointError("invariant-shift precision is invalid")
            natural = float(
                -np.sum(current_positive[chain], axis=0) @ positive_weight
                + np.sum(current_negative[chain], axis=0) @ negative_weight
            )
            delta = natural / precision + rng.normal() / np.sqrt(precision)
            draws[chain] = delta
            candidate_positive[chain] = (
                current_positive[chain] + delta * positive_direction
            )
            candidate_negative[chain] = (
                current_negative[chain] - delta * negative_direction
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            raise FloatingPointError(
                f"invariant shift {item.declaration.name!r} failed for chain {chain}"
            ) from error

    effects = state.effect_values.copy()
    effects[:, positive.effect_slice] = candidate_positive.reshape(
        candidate_positive.shape[0], -1
    )
    effects[:, negative.effect_slice] = candidate_negative.reshape(
        candidate_negative.shape[0], -1
    )
    predictor_error = _predictor_error(
        compiled, state.fixed_values, effects, state.predictors
    )
    output = GraphState._from_owned(
        state.fixed_values,
        effects,
        state.covariance_parameters,
        state.predictors,
        state.factor_log_likelihood,
    )
    combined_current = np.concatenate(
        (
            current_positive.reshape(current_positive.shape[0], -1),
            current_negative.reshape(current_negative.shape[0], -1),
        ),
        axis=1,
    )
    combined_candidate = np.concatenate(
        (
            candidate_positive.reshape(candidate_positive.shape[0], -1),
            candidate_negative.reshape(candidate_negative.shape[0], -1),
        ),
        axis=1,
    )
    return output, InvariantShiftStats(
        item.declaration.name,
        draws,
        _mean_squared_jump(combined_candidate, combined_current),
        predictor_error,
    )
