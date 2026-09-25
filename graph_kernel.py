"""State, initialization, fixed Student moves and covariance Gibbs primitives.

The likelihood is accessed only through :class:`FactorGraphScorer`.  Every
candidate predictor is scored before any part of the immutable state is
committed.  Collapsed random-term transitions live in graph_collapsed.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.linalg import solve_triangular

from .covariance import (
    inverse_wishart_factor_from_gram_rows,
)
from .covariance import (
    pack_covariance as _pack_covariance,
)
from .covariance import (
    unpack_covariance as _unpack_covariance,
)
from .factor_graph import (
    CompiledFactorGraph,
    CompiledRandomEffectTerm,
    FactorGraphScorer,
    GraphLikelihoodCost,
)
from .model import Array, frozen


def _frozen_bool(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=bool, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class GraphState:
    """One state for several chains in the compiled flat coordinates."""

    fixed_values: Array
    effect_values: Array
    covariance_parameters: Array
    predictors: Array
    factor_log_likelihood: Array

    def __post_init__(self) -> None:
        fixed = np.asarray(self.fixed_values, dtype=float)
        effects = np.asarray(self.effect_values, dtype=float)
        covariance = np.asarray(self.covariance_parameters, dtype=float)
        predictors = np.asarray(self.predictors, dtype=float)
        likelihood = np.asarray(self.factor_log_likelihood, dtype=float)
        if fixed.ndim != 2 or effects.ndim != 2 or covariance.ndim != 2:
            raise ValueError("graph parameter arrays must be two-dimensional")
        chains = fixed.shape[0]
        if effects.shape[0] != chains or covariance.shape[0] != chains:
            raise ValueError("graph parameter arrays disagree on chain count")
        if predictors.ndim != 3 or predictors.shape[0] != chains:
            raise ValueError(
                "predictor cache must have shape (chains, factors, parameters)"
            )
        if likelihood.shape != predictors.shape[:2]:
            raise ValueError("factor likelihood cache disagrees with predictor cache")
        if not all(
            np.all(np.isfinite(values))
            for values in (fixed, effects, covariance, predictors)
        ):
            raise ValueError("graph parameters and predictors must be finite")
        if np.any(np.isnan(likelihood)) or np.any(np.isposinf(likelihood)):
            raise ValueError("factor likelihood cache contains NaN or +infinity")
        object.__setattr__(self, "fixed_values", frozen(fixed))
        object.__setattr__(self, "effect_values", frozen(effects))
        object.__setattr__(self, "covariance_parameters", frozen(covariance))
        object.__setattr__(self, "predictors", frozen(predictors))
        object.__setattr__(self, "factor_log_likelihood", frozen(likelihood))

    @classmethod
    def _from_owned(
        cls,
        fixed_values: Array,
        effect_values: Array,
        covariance_parameters: Array,
        predictors: Array,
        factor_log_likelihood: Array,
    ) -> GraphState:
        """Freeze checked arrays without copying them again."""

        state = object.__new__(cls)
        arrays = tuple(
            np.asarray(value, dtype=float)
            for value in (
                fixed_values,
                effect_values,
                covariance_parameters,
                predictors,
                factor_log_likelihood,
            )
        )
        for array in arrays:
            array.setflags(write=False)
        object.__setattr__(state, "fixed_values", arrays[0])
        object.__setattr__(state, "effect_values", arrays[1])
        object.__setattr__(state, "covariance_parameters", arrays[2])
        object.__setattr__(state, "predictors", arrays[3])
        object.__setattr__(state, "factor_log_likelihood", arrays[4])
        return state


@dataclass(frozen=True, slots=True)
class FixedBlockStats:
    name: str
    accepted: np.ndarray
    prior_standardized_squared_jump: Array
    cost: GraphLikelihoodCost

    def __post_init__(self) -> None:
        object.__setattr__(self, "accepted", _frozen_bool(self.accepted))
        object.__setattr__(
            self,
            "prior_standardized_squared_jump",
            frozen(self.prior_standardized_squared_jump),
        )


@dataclass(frozen=True, slots=True)
class RandomTermStats:
    name: str
    accepted: np.ndarray
    prior_standardized_squared_jump: Array
    cost: GraphLikelihoodCost

    def __post_init__(self) -> None:
        object.__setattr__(self, "accepted", _frozen_bool(self.accepted))
        object.__setattr__(
            self,
            "prior_standardized_squared_jump",
            frozen(self.prior_standardized_squared_jump),
        )


def _validate_rngs(
    rngs: Sequence[np.random.Generator], chains: int | None = None
) -> tuple[np.random.Generator, ...]:
    result = tuple(rngs)
    if not result or any(not isinstance(rng, np.random.Generator) for rng in result):
        raise TypeError("rngs must contain NumPy Generator instances")
    if len({id(rng) for rng in result}) != len(result):
        raise ValueError("each chain needs a distinct random generator")
    if chains is not None and len(result) != chains:
        raise ValueError("random-generator count must match the graph state")
    return result


def _validate_state(compiled: CompiledFactorGraph, state: GraphState) -> None:
    chains = state.fixed_values.shape[0]
    expected = (
        state.fixed_values.shape == (chains, compiled.fixed_dimension)
        and state.effect_values.shape == (chains, compiled.effect_dimension)
        and state.covariance_parameters.shape == (chains, compiled.covariance_dimension)
        and state.predictors.shape
        == (chains, compiled.factor_count, compiled.response_dimension)
        and state.factor_log_likelihood.shape == (chains, compiled.factor_count)
    )
    if not expected:
        raise ValueError("graph state dimensions do not match the compiled model")
    if not np.all(np.isfinite(state.factor_log_likelihood)):
        raise ValueError("the current graph state must have finite joint support")


def _sample_auxiliary(
    rng: np.random.Generator,
    cholesky: Array,
    degrees: float,
    scale: Array,
) -> Array:
    dimension = scale.size
    inverse = solve_triangular(
        cholesky,
        np.eye(dimension),
        lower=True,
        check_finite=False,
    )
    precision_diagonal = np.einsum("ij,ij->j", inverse, inverse)
    shape = 0.5 * (degrees + dimension)
    rate = degrees * precision_diagonal + 1.0 / np.square(scale)
    auxiliary = 1.0 / rng.gamma(shape=shape, scale=1.0 / rate)
    if np.any(auxiliary <= 0.0) or not np.all(np.isfinite(auxiliary)):
        raise FloatingPointError("Huang--Wand auxiliary draw is invalid")
    return auxiliary


def _sample_covariance_factor(
    rng: np.random.Generator,
    effects: Array,
    auxiliary: Array,
    degrees: float,
) -> Array:
    values = np.asarray(effects, dtype=float)
    dimension = values.shape[1]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        diagonal_scale = 2.0 * degrees / auxiliary
    if np.any(diagonal_scale <= 0.0) or not np.all(np.isfinite(diagonal_scale)):
        raise FloatingPointError("Huang--Wand conditional scale is invalid")
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("random effects are non-finite")
    return inverse_wishart_factor_from_gram_rows(
        rng,
        degrees + dimension - 1.0 + values.shape[0],
        np.vstack((np.diag(np.sqrt(diagonal_scale)), values)),
    )


def _sample_prior_covariance(
    rng: np.random.Generator,
    dimension: int,
    degrees: float,
    scale: Array,
) -> Array:
    auxiliary = 1.0 / rng.gamma(shape=0.5, scale=np.square(scale))
    if np.any(auxiliary <= 0.0) or not np.all(np.isfinite(auxiliary)):
        raise FloatingPointError("Huang--Wand prior auxiliary draw is invalid")
    diagonal_scale = 2.0 * degrees / auxiliary
    return inverse_wishart_factor_from_gram_rows(
        rng,
        degrees + dimension - 1.0,
        np.diag(np.sqrt(diagonal_scale)),
    )


def _score_panel(
    scorer: FactorGraphScorer,
    factor_indices: Array,
    predictors: Array,
    *,
    kernel: str,
    stage: str,
    executor: Executor | None,
) -> Array:
    """Score a ``chains x factors`` predictor panel."""

    indices = np.asarray(factor_indices, dtype=np.int64)
    values = np.asarray(predictors, dtype=float)
    if indices.ndim != 1 or values.ndim != 3 or values.shape[1] != indices.size:
        raise ValueError("factor score panel has incompatible shapes")
    chains, factors, _ = values.shape
    if factors == 0:
        return np.empty((chains, 0))
    return scorer.score_factors(
        indices,
        values,
        kernel=kernel,
        stage=stage,
        executor=executor,
    )


def initialize(
    compiled: CompiledFactorGraph,
    scorer: FactorGraphScorer,
    rngs: Sequence[np.random.Generator],
    *,
    maximum_attempts: int = 64,
    executor: Executor | None = None,
) -> GraphState:
    """Draw coherent complete initial states until every factor is finite.

    Draw all coefficients and covariances from their priors.

    A failed candidate is discarded as a whole: fixed coefficients, every
    random-effect family, covariances, predictors, and factor scores are drawn
    again for that chain.  Every submitted factor endpoint remains charged by
    ``scorer`` under the ``initialization`` stage and kernel labels.
    """

    generators = _validate_rngs(rngs)
    if (
        not isinstance(maximum_attempts, Integral)
        or isinstance(maximum_attempts, (bool, np.bool_))
        or maximum_attempts < 1
    ):
        raise ValueError("maximum_attempts must be a positive integer")
    chains = len(generators)
    fixed = np.empty((chains, compiled.fixed_dimension))
    effects = np.empty((chains, compiled.effect_dimension))
    covariance = np.empty((chains, compiled.covariance_dimension))
    predictors = np.empty((chains, compiled.factor_count, compiled.response_dimension))
    logs = np.empty((chains, compiled.factor_count))
    attempts = np.zeros(chains, dtype=np.int64)
    pending = np.arange(chains, dtype=np.int64)
    all_factors = np.arange(compiled.factor_count, dtype=np.int64)

    while pending.size:
        if np.any(attempts[pending] >= int(maximum_attempts)):
            unresolved = tuple(int(value) for value in pending)
            raise RuntimeError(
                "coherent graph initialization found no finite state for "
                f"chains {unresolved} after {maximum_attempts} attempts"
            )
        attempts[pending] += 1
        candidate_fixed = np.empty((pending.size, compiled.fixed_dimension))
        candidate_effects = np.empty((pending.size, compiled.effect_dimension))
        candidate_covariance = np.empty((pending.size, compiled.covariance_dimension))
        for position, chain_value in enumerate(pending):
            rng = generators[int(chain_value)]
            for block in compiled.fixed_blocks:
                candidate_fixed[position, block.coefficient_slice] = (
                    block.prior_mean
                    + block.prior_cholesky @ rng.normal(size=block.dimension)
                )
            for term in compiled.terms:
                cholesky = _sample_prior_covariance(
                    rng, term.dimension, term.huang_wand_df, term.huang_wand_scale
                )
                candidate_covariance[position, term.covariance_slice] = (
                    _pack_covariance(cholesky)
                )
                levels = len(term.level_names)
                candidate_effects[position, term.effect_slice] = (
                    rng.normal(size=(levels, term.dimension)) @ cholesky.T
                ).reshape(-1)

        candidate_predictors = compiled.build_predictors(
            candidate_fixed, candidate_effects
        )
        candidate_logs = _score_panel(
            scorer,
            all_factors,
            candidate_predictors,
            kernel="initialization",
            stage="initialization",
            executor=executor,
        )
        supported = np.all(np.isfinite(candidate_logs), axis=1)
        accepted_positions = np.flatnonzero(supported)
        if accepted_positions.size:
            accepted_chains = pending[accepted_positions]
            fixed[accepted_chains] = candidate_fixed[accepted_positions]
            effects[accepted_chains] = candidate_effects[accepted_positions]
            covariance[accepted_chains] = candidate_covariance[accepted_positions]
            predictors[accepted_chains] = candidate_predictors[accepted_positions]
            logs[accepted_chains] = candidate_logs[accepted_positions]
        pending = pending[~supported]

    state = GraphState._from_owned(fixed, effects, covariance, predictors, logs)
    _validate_state(compiled, state)
    return state


def _pcn_scale(value: object, label: str) -> float:
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value)
        or not 0.0 < float(value) <= 1.0
    ):
        raise ValueError(f"{label} must lie in (0, 1]")
    return float(value)


def _one_term_scale(
    term: CompiledRandomEffectTerm, value: float | Sequence[float]
) -> Array:
    name = term.name
    levels = len(term.level_names)
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        return frozen(np.full(levels, _pcn_scale(value, f"term scale for {name}")))
    result = np.asarray(value, dtype=float)
    if result.shape != (levels,):
        raise ValueError(f"term scale for {name} must have one entry per level")
    if np.any(~np.isfinite(result)) or np.any(result <= 0.0) or np.any(result > 1.0):
        raise ValueError(f"term scales for {name} must lie in (0, 1]")
    return frozen(result)


def _fixed_block_pcn(
    compiled: CompiledFactorGraph,
    scorer: FactorGraphScorer,
    state: GraphState,
    rngs: tuple[np.random.Generator, ...],
    block_index: int,
    scale: float,
    stage: str,
    executor: Executor | None,
    guide,
) -> tuple[GraphState, FixedBlockStats]:
    block = compiled.fixed_blocks[block_index]
    before = scorer.cost
    current = state.fixed_values[:, block.coefficient_slice]
    candidate, reference_correction = guide.fixed_candidates(
        compiled, state, rngs, block, scale
    )
    reference_correction += guide.block_log_correction(
        current, candidate, block.prior_mean, block.prior_cholesky
    )

    factor_indices, delta_eta = compiled.fixed_delta(block.index, candidate - current)
    indices = np.asarray(factor_indices, dtype=np.int64)
    proposed_predictors = state.predictors[:, indices] + delta_eta
    proposed_logs, _ = _score_changed_panel(
        scorer,
        indices,
        proposed_predictors,
        state.predictors[:, indices],
        state.factor_log_likelihood[:, indices],
        kernel=f"fixed:{block.name}",
        stage=stage,
        executor=executor,
    )
    differences = proposed_logs - state.factor_log_likelihood[:, indices]
    log_ratio = np.sum(differences, axis=1) + reference_correction
    if np.any(np.isnan(log_ratio)):
        raise FloatingPointError("fixed endpoint correction is NaN")
    accepted = np.empty(current.shape[0], dtype=bool)
    for chain, rng in enumerate(rngs):
        accepted[chain] = np.log(rng.random()) < min(0.0, log_ratio[chain])

    fixed = state.fixed_values.copy()
    fixed[:, block.coefficient_slice] = np.where(accepted[:, None], candidate, current)
    predictors = state.predictors.copy()
    logs = state.factor_log_likelihood.copy()
    if indices.size:
        predictors[:, indices] = np.where(
            accepted[:, None, None],
            proposed_predictors,
            state.predictors[:, indices],
        )
        logs[:, indices] = np.where(
            accepted[:, None],
            proposed_logs,
            state.factor_log_likelihood[:, indices],
        )

    displacement = solve_triangular(
        block.prior_cholesky,
        (candidate - current).T,
        lower=True,
        check_finite=False,
    ).T
    squared_jump = np.where(
        accepted,
        np.einsum("ij,ij->i", displacement, displacement) / block.dimension,
        0.0,
    )
    result = GraphState._from_owned(
        fixed,
        state.effect_values,
        state.covariance_parameters,
        predictors,
        logs,
    )
    return result, FixedBlockStats(
        block.name,
        accepted,
        squared_jump,
        scorer.cost - before,
    )


def fixed_block_pcn(
    compiled: CompiledFactorGraph,
    scorer: FactorGraphScorer,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    block: str | int,
    scale: float,
    *,
    stage: str = "production",
    executor: Executor | None = None,
    guide,
) -> tuple[GraphState, FixedBlockStats]:
    """Update one fixed block with an exactly corrected Student proposal."""

    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a nonempty string")
    if isinstance(block, str):
        matches = [item.index for item in compiled.fixed_blocks if item.name == block]
        if not matches:
            raise KeyError(f"unknown fixed block {block!r}")
        index = matches[0]
    elif isinstance(block, Integral) and not isinstance(block, (bool, np.bool_)):
        index = int(block)
        if index < 0 or index >= len(compiled.fixed_blocks):
            raise IndexError("fixed block index is out of range")
    else:
        raise TypeError("block must be a fixed block name or index")
    return _fixed_block_pcn(
        compiled,
        scorer,
        state,
        generators,
        index,
        _pcn_scale(scale, "fixed scale"),
        stage,
        executor,
        guide,
    )


def _update_covariances(
    compiled: CompiledFactorGraph,
    state: GraphState,
    rngs: tuple[np.random.Generator, ...],
    scans: int,
) -> GraphState:
    covariance = state.covariance_parameters.copy()
    for term in compiled.terms:
        effects = np.asarray(compiled.effect_view(state.effect_values, term.index))
        for chain, rng in enumerate(rngs):
            try:
                cholesky = _unpack_covariance(
                    covariance[chain, term.covariance_slice], term.dimension
                )
                for _ in range(scans):
                    auxiliary = _sample_auxiliary(
                        rng,
                        cholesky,
                        term.huang_wand_df,
                        term.huang_wand_scale,
                    )
                    cholesky = _sample_covariance_factor(
                        rng,
                        effects[chain],
                        auxiliary,
                        term.huang_wand_df,
                    )
                covariance[chain, term.covariance_slice] = _pack_covariance(cholesky)
            except (
                ValueError,
                FloatingPointError,
                OverflowError,
                np.linalg.LinAlgError,
            ) as error:
                raise FloatingPointError(
                    f"Huang--Wand covariance draw failed for term {term.name!r}, "
                    f"chain {chain}"
                ) from error
    return GraphState._from_owned(
        state.fixed_values,
        state.effect_values,
        covariance,
        state.predictors,
        state.factor_log_likelihood,
    )


def update_covariances(
    compiled: CompiledFactorGraph,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    *,
    scans: int = 1,
) -> GraphState:
    """Update every zero-mean Huang--Wand family without likelihood calls."""

    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    if (
        not isinstance(scans, Integral)
        or isinstance(scans, (bool, np.bool_))
        or scans < 1
    ):
        raise ValueError("scans must be a positive integer")
    return _update_covariances(compiled, state, generators, int(scans))


def _score_changed_panel(
    scorer,
    indices,
    predictors,
    cached_predictors,
    cached_logs,
    *,
    kernel,
    stage,
    executor,
):
    """Reuse identical factor inputs; batch equal changed-chain masks together."""
    changed = np.any(predictors != cached_predictors, axis=-1)
    groups = {}
    for factor in range(len(indices)):
        mask = changed[:, factor]
        if np.any(mask):
            groups.setdefault(mask.tobytes(), []).append(factor)
    output = cached_logs.copy()
    for factors in groups.values():
        columns = np.asarray(factors, dtype=np.int64)
        chains = np.flatnonzero(changed[:, columns[0]])
        selection = np.ix_(chains, columns)
        output[selection] = _score_panel(
            scorer,
            indices[columns],
            predictors[selection],
            kernel=kernel,
            stage=stage,
            executor=executor,
        )
    observer = getattr(scorer, "proposal_observer", None)
    if observer is not None:
        observer(indices, cached_predictors, predictors, cached_logs, output)
    return output, int(changed.size - np.count_nonzero(changed))
