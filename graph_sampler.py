"""Public orchestration for the exact factor-graph MCMC engine."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import InitVar, dataclass, field
from hashlib import sha256
from numbers import Integral
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.special import expit

from framework.covariance import unpack_covariance

from .factor_graph import (
    CompiledFactorGraph,
    FactorGraphModel,
    FactorGraphScorer,
    GraphLikelihoodCost,
    compile_factor_graph,
)
from .graph_blocks import (
    CommunityPlan,
    CommunityStats,
    GraphCommunity,
    build_random_effect_communities,
    prepare_communities,
    prepared_community_sweep,
    validate_communities,
)
from .graph_checkpoint import load_record, record_digest, save_record
from .graph_kernel import (
    FixedBlockStats,
    GraphState,
    RandomTermStats,
    fixed_block_pcn,
    initialize,
    random_term_pcn,
    transition,
    update_covariances,
)
from .graph_nullspace import NullspacePlan, nullspace_update, prepare_nullspace
from .graph_quadratic import (
    MixtureGuide,
    QuadraticGuide,
    fit_quadratic,
    quadratic_joint,
)
from .graph_scale import noncentered_scale_update, scale_selection_probabilities
from .model import HuangWandModel

Array = np.ndarray
_CHECKPOINT_SCHEMA = 3


def _readonly(values: Any, *, dtype: Any = float, copy: bool = True) -> np.ndarray:
    result = (
        np.array(values, dtype=dtype, copy=True)
        if copy
        else np.asarray(values, dtype=dtype)
    )
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class TermHierarchyDraws:
    """Packed draws with a lazily materialized covariance factor."""

    packed: Array
    dimension: int
    _cholesky_cache: Array | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _take_ownership: InitVar[bool] = False

    def __post_init__(self, _take_ownership: bool) -> None:
        packed = np.asarray(self.packed, dtype=float)
        if (
            not isinstance(self.dimension, Integral)
            or isinstance(self.dimension, (bool, np.bool_))
            or self.dimension < 1
        ):
            raise ValueError("hierarchy dimension must be a positive integer")
        dimension = int(self.dimension)
        size = dimension + dimension * (dimension - 1) // 2
        if packed.ndim != 3 or packed.shape[-1] != size:
            raise ValueError("hierarchy packed draws have the wrong shape")
        if not np.all(np.isfinite(packed)):
            raise ValueError("hierarchy packed draws must be finite")
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "packed", _readonly(packed, copy=not _take_ownership))

    @property
    def cholesky(self) -> Array:
        cached = self._cholesky_cache
        if cached is None:
            cached = _readonly(
                unpack_covariance(self.packed, self.dimension), copy=False
            )
            object.__setattr__(self, "_cholesky_cache", cached)
        return cached

    @property
    def covariance(self) -> Array:
        return np.einsum("...ik,...jk->...ij", self.cholesky, self.cholesky)

    @property
    def scale(self) -> Array:
        return np.exp(self.packed[..., : self.dimension])

    @property
    def correlation(self) -> Array:
        covariance = self.covariance
        scale = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
        return covariance / scale[..., :, None] / scale[..., None, :]


@dataclass(frozen=True, slots=True)
class AcceptanceSummary:
    """Descriptive movement totals; no pass/fail threshold is applied."""

    accepted: Array
    attempted: Array
    mean_prior_squared_jump: Array

    def __post_init__(self) -> None:
        accepted = np.asarray(self.accepted, dtype=np.int64)
        attempted = np.asarray(self.attempted, dtype=np.int64)
        jump = np.asarray(self.mean_prior_squared_jump, dtype=float)
        if accepted.shape != attempted.shape or accepted.shape != jump.shape:
            raise ValueError("acceptance summary shapes disagree")
        if np.any(accepted < 0) or np.any(attempted < accepted):
            raise ValueError("acceptance counts are invalid")
        object.__setattr__(self, "accepted", _readonly(accepted, dtype=np.int64))
        object.__setattr__(self, "attempted", _readonly(attempted, dtype=np.int64))
        object.__setattr__(self, "mean_prior_squared_jump", _readonly(jump))

    @property
    def rate(self) -> Array:
        return np.divide(
            self.accepted,
            self.attempted,
            out=np.zeros_like(self.mean_prior_squared_jump),
            where=self.attempted > 0,
        )


@dataclass(frozen=True, slots=True)
class StructuralMovementSummary:
    """Movement from a structural or noncentered coordinate update."""

    updates: int
    mean_squared_jump: float
    maximum_predictor_error: float

    def __post_init__(self) -> None:
        if self.updates < 0:
            raise ValueError("structural update count cannot be negative")
        if self.mean_squared_jump < 0.0 or not np.isfinite(self.mean_squared_jump):
            raise ValueError("structural mean squared jump is invalid")
        if self.maximum_predictor_error < 0.0 or not np.isfinite(
            self.maximum_predictor_error
        ):
            raise ValueError("structural predictor error is invalid")


@dataclass(frozen=True, slots=True)
class GraphMCMCResult:
    """Named posterior draws and complete measured likelihood cost."""

    fixed_draws: Mapping[str, Array]
    effect_draws: Mapping[str, Array]
    hierarchy_draws: Mapping[str, TermHierarchyDraws]
    factor_log_likelihood: Array
    predictor_mean: Array
    predictor_sd: Array
    predictor_draws: Array | None
    fixed_acceptance: Mapping[str, AcceptanceSummary]
    term_acceptance: Mapping[str, AcceptanceSummary]
    community_acceptance: Mapping[str, AcceptanceSummary]
    structural_movement: Mapping[str, StructuralMovementSummary]
    fixed_scales: Mapping[str, float]
    term_scales: Mapping[str, Array]
    community_scales: Mapping[str, float]
    communities: tuple[GraphCommunity, ...]
    cost: GraphLikelihoodCost
    factor_cost: Mapping[str, GraphLikelihoodCost]
    evaluator_cost: Mapping[str, GraphLikelihoodCost]
    kernel_cost: Mapping[str, GraphLikelihoodCost]
    stage_cost: Mapping[str, GraphLikelihoodCost]
    response_names: tuple[str, ...]
    factor_names: tuple[str, ...]
    warmup_iterations: int
    wall_seconds: float
    checkpoint_path: str | None
    _legacy_model: HuangWandModel | None = field(
        default=None, repr=False, compare=False
    )
    transport_diagnostics: Mapping[str, Mapping[str, float | int]] = field(
        default_factory=dict, kw_only=True
    )
    discovery_diagnostics: Mapping[str, Any] = field(default_factory=dict, kw_only=True)
    _take_ownership: InitVar[bool] = False

    def __post_init__(self, _take_ownership: bool) -> None:
        copy = not _take_ownership
        object.__setattr__(
            self,
            "fixed_draws",
            MappingProxyType(
                {
                    name: _readonly(value, copy=copy)
                    for name, value in self.fixed_draws.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "effect_draws",
            MappingProxyType(
                {
                    name: _readonly(value, copy=copy)
                    for name, value in self.effect_draws.items()
                }
            ),
        )
        object.__setattr__(
            self, "hierarchy_draws", MappingProxyType(dict(self.hierarchy_draws))
        )
        object.__setattr__(
            self,
            "factor_log_likelihood",
            _readonly(self.factor_log_likelihood, copy=copy),
        )
        object.__setattr__(
            self, "predictor_mean", _readonly(self.predictor_mean, copy=copy)
        )
        object.__setattr__(
            self, "predictor_sd", _readonly(self.predictor_sd, copy=copy)
        )
        if self.predictor_draws is not None:
            object.__setattr__(
                self,
                "predictor_draws",
                _readonly(self.predictor_draws, copy=copy),
            )
        for name in (
            "fixed_acceptance",
            "term_acceptance",
            "community_acceptance",
            "structural_movement",
            "fixed_scales",
            "term_scales",
            "community_scales",
            "factor_cost",
            "evaluator_cost",
            "kernel_cost",
            "stage_cost",
            "discovery_diagnostics",
        ):
            value = dict(getattr(self, name))
            if name == "term_scales":
                value = {key: _readonly(item, copy=copy) for key, item in value.items()}
            object.__setattr__(self, name, MappingProxyType(value))
        object.__setattr__(self, "communities", tuple(self.communities))
        object.__setattr__(
            self,
            "transport_diagnostics",
            MappingProxyType(
                {
                    name: MappingProxyType(dict(values))
                    for name, values in self.transport_diagnostics.items()
                }
            ),
        )

    @property
    def chains(self) -> int:
        return int(self.factor_log_likelihood.shape[0])

    @property
    def iterations(self) -> int:
        return int(self.factor_log_likelihood.shape[1])

    @property
    def log_likelihood(self) -> Array:
        """Compatibility alias for the factor log-likelihood draws."""

        return self.factor_log_likelihood

    @property
    def total_log_likelihood(self) -> Array:
        return np.sum(self.factor_log_likelihood, axis=-1)

    @property
    def global_draws(self) -> Array:
        """Legacy unary ``[mean, covariance]`` packed draws."""

        if self._legacy_model is None:
            raise AttributeError(
                "global_draws is defined only for a legacy HuangWandModel"
            )
        return np.concatenate(
            (self.fixed_draws["population"], self.hierarchy_draws["site"].packed),
            axis=-1,
        )

    @property
    def local_draws(self) -> Array:
        """Legacy unary local coordinates reconstructed as mean plus deviation."""

        if self._legacy_model is None:
            raise AttributeError(
                "local_draws is defined only for a legacy HuangWandModel"
            )
        return self.fixed_draws["population"][:, :, None, :] + self.effect_draws["site"]


@dataclass(frozen=True, slots=True)
class _SweepStats:
    fixed_blocks: tuple[FixedBlockStats, ...]
    random_terms: tuple[RandomTermStats, ...]
    communities: tuple[CommunityStats, ...]
    structural: tuple[tuple[str, float, float], ...]
    cost: GraphLikelihoodCost


def _spawn_rngs(seed: int, chains: int) -> tuple[np.random.Generator, ...]:
    sequence = np.random.SeedSequence(int(seed))
    return tuple(np.random.default_rng(child) for child in sequence.spawn(chains))


def _restore_rngs(
    states: Sequence[Mapping[str, Any]],
) -> tuple[np.random.Generator, ...]:
    output: list[np.random.Generator] = []
    for state in states:
        kind = state.get("bit_generator")
        constructor = getattr(np.random, str(kind), None)
        if constructor is None:
            raise ValueError(f"unsupported NumPy bit generator {kind!r}")
        bit_generator = constructor()
        bit_generator.state = dict(state)
        output.append(np.random.Generator(bit_generator))
    return tuple(output)


def _initial_scales(
    compiled: CompiledFactorGraph,
    fixed_overrides: Mapping[str, float] | None,
    term_overrides: Mapping[str, float | Sequence[float]] | None,
) -> tuple[dict[str, float], dict[str, Array]]:
    fixed = {block.name: float(block.pcn_scale) for block in compiled.fixed_blocks}
    if fixed_overrides is not None:
        unknown = set(fixed_overrides) - set(fixed)
        if unknown:
            raise ValueError(f"unknown fixed scale names: {sorted(unknown)!r}")
        fixed.update({name: float(value) for name, value in fixed_overrides.items()})
    terms = {
        term.name: np.full(term.levels, term.pcn_scale, dtype=float)
        for term in compiled.terms
    }
    if term_overrides is not None:
        unknown = set(term_overrides) - set(terms)
        if unknown:
            raise ValueError(f"unknown term scale names: {sorted(unknown)!r}")
        for term in compiled.terms:
            if term.name not in term_overrides:
                continue
            value = np.asarray(term_overrides[term.name], dtype=float)
            if value.ndim == 0:
                value = np.full(term.levels, float(value))
            if value.shape != (term.levels,):
                raise ValueError(
                    f"term scale {term.name!r} must be scalar or one per level"
                )
            terms[term.name] = value.copy()
    for name, value in fixed.items():
        if not np.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(f"fixed scale {name!r} must lie in (0, 1]")
    for name, value in terms.items():
        if np.any(~np.isfinite(value)) or np.any(value <= 0.0) or np.any(value > 1.0):
            raise ValueError(f"term scales {name!r} must lie in (0, 1]")
    return fixed, terms


def _resolve_communities(
    compiled: CompiledFactorGraph,
    communities: Sequence[GraphCommunity] | None,
    maximum_dimension: int | None,
    scale_values: float | Mapping[str, float] | None,
) -> tuple[tuple[GraphCommunity, ...], dict[str, float]]:
    if communities is not None and maximum_dimension is not None:
        raise ValueError("pass communities or maximum_community_dimension, not both")
    if communities is not None:
        declarations = validate_communities(compiled, communities)
    elif maximum_dimension is not None:
        declarations = build_random_effect_communities(compiled, maximum_dimension)
    else:
        declarations = ()
    if not declarations:
        if scale_values is not None:
            raise ValueError("community_scales requires a community partition")
        return (), {}
    if scale_values is None:
        resolved = {
            item.name: min(
                compiled.terms[term_index].pcn_scale
                for term_index, _ in item.term_levels
            )
            for item in declarations
        }
    elif isinstance(scale_values, Mapping):
        if set(scale_values) != {item.name for item in declarations}:
            raise ValueError("community_scales keys must match community names")
        resolved = {name: float(value) for name, value in scale_values.items()}
    else:
        resolved = {item.name: float(scale_values) for item in declarations}
    if any(
        not np.isfinite(value) or not 0.0 < value <= 1.0 for value in resolved.values()
    ):
        raise ValueError("community scales must lie in (0, 1]")
    return declarations, resolved


def _adapt_scale(value: Array, rate: Array, target: float, step: float) -> Array:
    clipped = np.clip(np.asarray(value, dtype=float), 1e-12, 1.0 - 1e-12)
    log_odds = np.log(clipped) - np.log1p(-clipped)
    return np.asarray(expit(log_odds + step * (rate - target)), dtype=float)


def _initial_transport_tuning(compiled, covariance_transport):
    if covariance_transport == "none":
        return {}
    output = {
        term.name: {
            f"{stage}_scalar_{metric}": 0
            for stage in ("warmup", "production")
            for metric in ("updates", "attempted", "accepted", "density_evaluations")
        }
        for term in compiled.terms
    }
    if covariance_transport != "hamiltonian":
        return output
    for values in output.values():
        values.update(
            {
                "step_size": 0.05,
                **{
                    f"{stage}_{metric}": 0
                    for stage in ("warmup", "production")
                    for metric in (
                        "updates",
                        "attempted",
                        "accepted",
                        "invalid",
                        "gradient_evaluations",
                        "scored",
                        "unsupported",
                    )
                },
                **{
                    f"{stage}_{metric}": 0.0
                    for stage in ("warmup", "production")
                    for metric in (
                        "log_scale_jump_sum",
                        "partial_correlation_jump_sum",
                        "energy_defect_abs_sum",
                        "proxy_acceptance_sum",
                        "residual_acceptance_sum",
                        "corrected_acceptance_sum",
                    )
                },
            }
        )
    return output


def _record_hamiltonian(tuning, stats, stage, adapt):
    tuning[f"{stage}_updates"] += 1
    tuning[f"{stage}_attempted"] += stats.accepted.size
    tuning[f"{stage}_accepted"] += int(np.count_nonzero(stats.accepted))
    tuning[f"{stage}_invalid"] += int(np.count_nonzero(stats.invalid))
    tuning[f"{stage}_gradient_evaluations"] += stats.gradient_evaluations
    tuning[f"{stage}_log_scale_jump_sum"] += float(np.sum(stats.squared_log_scale_jump))
    tuning[f"{stage}_partial_correlation_jump_sum"] += float(
        np.sum(stats.squared_partial_correlation_jump)
    )
    scored = np.isfinite(stats.energy_defect) & ~np.isnan(stats.residual_change)
    energy, residual = stats.energy_defect[scored], stats.residual_change[scored]
    tuning[f"{stage}_scored"] += int(np.count_nonzero(scored))
    tuning[f"{stage}_unsupported"] += int(np.count_nonzero(np.isneginf(residual)))
    tuning[f"{stage}_energy_defect_abs_sum"] += float(np.sum(abs(energy)))
    # These are descriptive probabilities for the same endpoint, not separate
    # accept/reject stages. Outside-support endpoints contribute zero.
    for label, ratio in (
        ("proxy", energy),
        ("residual", residual),
        ("corrected", energy + residual),
    ):
        tuning[f"{stage}_{label}_acceptance_sum"] += float(
            np.sum(np.exp(np.minimum(0.0, ratio)))
        )
    if adapt:
        if stage != "warmup":
            raise RuntimeError("Hamiltonian adaptation is restricted to warm-up")
        gain = tuning["warmup_updates"] ** -0.6
        tuning["step_size"] = float(
            np.clip(
                tuning["step_size"] * np.exp(gain * (np.mean(stats.accepted) - 0.65)),
                1e-5,
                0.5,
            )
        )


def _graph_transition(
    compiled: CompiledFactorGraph,
    scorer: FactorGraphScorer,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    *,
    fixed_scales: Mapping[str, float],
    term_scales: Mapping[str, Array],
    covariance_scans: int,
    stage: str,
    executor: Any,
    use_structural_routes: bool,
    communities: tuple[GraphCommunity, ...],
    community_plan: CommunityPlan | None,
    community_scales: Mapping[str, float],
    guide: QuadraticGuide | MixtureGuide | None = None,
    joint: bool = False,
    nullspace_plan: NullspacePlan | None = None,
    interweave: str = "none",
    covariance_transport: str = "none",
    scale_probabilities: Mapping[str, Array] | None = None,
    transport_tuning: dict[str, dict] | None = None,
    adapt_transport: bool = False,
    sweep: int = 0,
) -> tuple[GraphState, _SweepStats]:
    """Choose the generic scan or certified likelihood-saving coordinates."""

    if guide is not None and joint:
        scale = min(
            [*fixed_scales.values(), *(float(np.min(v)) for v in term_scales.values())]
        )
        output, fixed, terms, cost = quadratic_joint(
            compiled, scorer, state, rngs, scale, guide, stage, executor
        )
        if covariance_scans:
            output = update_covariances(compiled, output, rngs, scans=covariance_scans)
        return output, _SweepStats(fixed, terms, (), (), cost)

    if (
        covariance_scans > 0
        and guide is None
        and nullspace_plan is None
        and interweave == "none"
        and not communities
        and (
            not use_structural_routes
            or not (
                compiled.centered_associations
                or compiled.invariant_shifts
                or compiled.nested_routes
            )
        )
    ):
        output, stats = transition(
            compiled,
            scorer,
            state,
            rngs,
            fixed_scales=fixed_scales,
            term_scales=term_scales,
            covariance_scans=covariance_scans,
            stage=stage,
            executor=executor,
        )
        return output, _SweepStats(
            stats.fixed_blocks, stats.random_terms, (), (), stats.cost
        )

    # Imported lazily to keep the low-level kernel free of a circular
    # dependency: structural kernels themselves use its pCN primitives.
    from .graph_structure import (
        centered_association_update,
        invariant_shift_update,
        nested_route_update,
    )

    before = scorer.cost
    output = state
    fixed_stats: list[FixedBlockStats] = []
    term_stats: list[RandomTermStats] = []
    structural_stats: list[tuple[str, float, float]] = []
    if nullspace_plan is not None:
        output, fiber_stats = nullspace_update(nullspace_plan, output, rngs)
        structural_stats.append(
            (
                "joint_nullspace",
                float(np.mean(fiber_stats.squared_jump)),
                fiber_stats.maximum_predictor_error,
            )
        )
    if communities and use_structural_routes and compiled.nested_routes:
        raise ValueError(
            "community blocks and strict nested routes cannot be active together"
        )
    nested_fixed = (
        {route.fixed_index for route in compiled.nested_routes}
        if use_structural_routes
        else set()
    )
    nested_terms = (
        {
            index
            for route in compiled.nested_routes
            for index in (route.parent_index, route.child_index)
        }
        if use_structural_routes
        else set()
    )
    associated_fixed = (
        {
            item.fixed_index
            for item in compiled.centered_associations
            if item.fixed_index not in nested_fixed
            and item.term_index not in nested_terms
        }
        if use_structural_routes
        else set()
    )

    for association in (
        compiled.centered_associations
        if use_structural_routes and nullspace_plan is None
        else ()
    ):
        if (
            association.fixed_index in nested_fixed
            or association.term_index in nested_terms
        ):
            continue
        output, centered_stats = centered_association_update(
            compiled, output, rngs, association
        )
        structural_stats.append(
            (
                f"centered:{centered_stats.name}",
                float(
                    0.5
                    * np.mean(
                        centered_stats.fixed_squared_jump
                        + centered_stats.effect_squared_jump
                    )
                ),
                centered_stats.maximum_predictor_error,
            )
        )
    due_location = (
        sweep % len(compiled.fixed_blocks)
        if compiled.fixed_blocks and interweave in ("location", "both")
        else None
    )
    for block in compiled.fixed_blocks:
        if block.index in nested_fixed or (
            block.index in associated_fixed and block.index != due_location
        ):
            continue
        output, stats = fixed_block_pcn(
            compiled,
            scorer,
            output,
            rngs,
            block.index,
            fixed_scales[block.name],
            stage=stage,
            executor=executor,
            guide=guide,
        )
        fixed_stats.append(stats)

    community_stats: tuple[CommunityStats, ...] = ()
    if communities:
        if community_plan is None:
            raise RuntimeError("an active community partition has no prepared plan")
        output, stats = prepared_community_sweep(
            community_plan,
            scorer,
            output,
            rngs,
            scales=community_scales,
            stage=stage,
            executor=executor,
        )
        community_stats = stats.communities
    else:
        route_at: dict[int, Any] = {}
        for route in compiled.nested_routes if use_structural_routes else ():
            route_at[min(route.parent_index, route.child_index)] = route
        handled_terms: set[int] = set()
        for term in compiled.terms:
            if term.index in handled_terms:
                continue
            route = route_at.get(term.index)
            if route is not None:
                child = compiled.terms[route.child_index]
                output, nested_stats = nested_route_update(
                    compiled,
                    scorer,
                    output,
                    rngs,
                    route,
                    term_scales[child.name],
                    stage=stage,
                    executor=executor,
                )
                term_stats.append(nested_stats.child)
                structural_stats.append(
                    (
                        f"nested:{nested_stats.name}",
                        float(
                            np.mean(
                                nested_stats.fixed_squared_jump
                                + nested_stats.parent_squared_jump
                                + nested_stats.child_recovery_squared_jump
                            )
                            / 3.0
                        ),
                        nested_stats.maximum_predictor_error,
                    )
                )
                handled_terms.update((route.parent_index, route.child_index))
                continue
            if term.index in nested_terms:
                continue
            output, stats = random_term_pcn(
                compiled,
                scorer,
                output,
                rngs,
                term.index,
                term_scales[term.name],
                stage=stage,
                executor=executor,
                guide=guide,
            )
            term_stats.append(stats)
            handled_terms.add(term.index)

    for shift in (
        compiled.invariant_shifts
        if use_structural_routes and nullspace_plan is None
        else ()
    ):
        output, shift_stats = invariant_shift_update(compiled, output, rngs, shift)
        structural_stats.append(
            (
                f"shift:{shift_stats.name}",
                float(np.mean(shift_stats.effect_squared_jump)),
                shift_stats.maximum_predictor_error,
            )
        )
    if covariance_scans:
        output = update_covariances(compiled, output, rngs, scans=covariance_scans)
    if covariance_scans and interweave in ("scales", "both"):
        for term in compiled.terms:
            if (
                covariance_transport == "hamiltonian"
                and guide is not None
                and sweep % 2 == 0
            ):
                from .graph_hamiltonian import surrogate_hamiltonian_update

                if transport_tuning is None:
                    raise RuntimeError("Hamiltonian transport has no tuning state")
                tuning = transport_tuning[term.name]
                output, scale_stats = surrogate_hamiltonian_update(
                    compiled,
                    scorer,
                    output,
                    rngs,
                    term.index,
                    guide=guide,
                    step_size=tuning["step_size"],
                    stage=stage,
                    executor=executor,
                )
                _record_hamiltonian(tuning, scale_stats, stage, adapt_transport)
                structural_stats.append(
                    (
                        f"covariance_transport:{term.name}",
                        float(np.mean(scale_stats.squared_log_scale_jump)),
                        0.0,
                    )
                )
            if covariance_transport != "none" and guide is not None:
                from .graph_transport import surrogate_scale_update

                output, scale_stats = surrogate_scale_update(
                    compiled,
                    scorer,
                    output,
                    rngs,
                    term.index,
                    guide=guide,
                    stage=stage,
                    executor=executor,
                    probabilities=(scale_probabilities or {}).get(term.name),
                )
                if transport_tuning is None:
                    raise RuntimeError("scalar transport has no diagnostic counters")
                tuning = transport_tuning[term.name]
                tuning[f"{stage}_scalar_updates"] += 1
                tuning[f"{stage}_scalar_attempted"] += scale_stats.accepted.size
                tuning[f"{stage}_scalar_accepted"] += int(
                    np.count_nonzero(scale_stats.accepted)
                )
                tuning[f"{stage}_scalar_density_evaluations"] += (
                    scale_stats.cheap_evaluations
                )
            else:
                output, scale_stats = noncentered_scale_update(
                    compiled,
                    scorer,
                    output,
                    rngs,
                    term.index,
                    stage=stage,
                    executor=executor,
                    probabilities=(scale_probabilities or {}).get(term.name),
                )
            structural_stats.append(
                (
                    (
                        f"covariance_transport:{term.name}"
                        if covariance_transport != "none" and guide is not None
                        else f"noncentered_scale:{term.name}"
                    ),
                    float(np.mean(scale_stats.squared_log_scale_jump)),
                    0.0,
                )
            )
    return output, _SweepStats(
        tuple(fixed_stats),
        tuple(term_stats),
        community_stats,
        tuple(structural_stats),
        scorer.cost - before,
    )


def _cost_map(record: Mapping[str, Any] | None) -> dict[str, GraphLikelihoodCost]:
    if record is None:
        return {}
    return {
        name: GraphLikelihoodCost.from_record(value) for name, value in record.items()
    }


def _merge_cost_maps(
    left: Mapping[str, GraphLikelihoodCost],
    right: Mapping[str, GraphLikelihoodCost],
) -> dict[str, GraphLikelihoodCost]:
    result: dict[str, GraphLikelihoodCost] = {}
    for name in sorted(set(left) | set(right)):
        if name in left and name in right:
            result[name] = left[name] + right[name]
        elif name in left:
            result[name] = left[name]
        else:
            result[name] = right[name]
    return result


def _cost_records(
    values: Mapping[str, GraphLikelihoodCost],
) -> dict[str, dict[str, int | float]]:
    return {name: value.to_record() for name, value in values.items()}


def _empty_movement(
    compiled: CompiledFactorGraph,
    communities: Sequence[GraphCommunity] = (),
) -> dict[str, dict[str, Array]]:
    fixed = {
        block.name: {
            "accepted": np.zeros(1, dtype=np.int64),
            "attempted": np.zeros(1, dtype=np.int64),
            "jump_sum": np.zeros(1),
        }
        for block in compiled.fixed_blocks
    }
    terms = {
        term.name: {
            "accepted": np.zeros(term.levels, dtype=np.int64),
            "attempted": np.zeros(term.levels, dtype=np.int64),
            "jump_sum": np.zeros(term.levels),
        }
        for term in compiled.terms
    }
    community = {
        item.name: {
            "accepted": np.zeros(1, dtype=np.int64),
            "attempted": np.zeros(1, dtype=np.int64),
            "jump_sum": np.zeros(1),
        }
        for item in communities
    }
    structural_names = (
        "joint_nullspace",
        *(f"noncentered_scale:{term.name}" for term in compiled.terms),
        *(f"covariance_transport:{term.name}" for term in compiled.terms),
        *(
            f"centered:{item.declaration.name}"
            for item in compiled.centered_associations
        ),
        *(f"shift:{item.declaration.name}" for item in compiled.invariant_shifts),
        *(f"nested:{item.declaration.name}" for item in compiled.nested_routes),
    )
    structural = {
        name: {
            "updates": np.zeros(1, dtype=np.int64),
            "jump_sum": np.zeros(1),
            "maximum_error": np.zeros(1),
        }
        for name in structural_names
    }
    return {
        "fixed": fixed,
        "terms": terms,
        "communities": community,
        "structural": structural,
    }


def _accumulate_movement(
    movement: dict[str, dict[str, dict[str, Array]]], stats: _SweepStats
) -> None:
    for item in stats.fixed_blocks:
        destination = movement["fixed"][item.name]
        destination["accepted"] += np.asarray([np.count_nonzero(item.accepted)])
        destination["attempted"] += np.asarray([item.accepted.size])
        destination["jump_sum"] += np.asarray(
            [np.sum(item.prior_standardized_squared_jump)]
        )
    for item in stats.random_terms:
        destination = movement["terms"][item.name]
        destination["accepted"] += np.sum(item.accepted, axis=0, dtype=np.int64)
        destination["attempted"] += item.accepted.shape[0]
        destination["jump_sum"] += np.sum(item.prior_standardized_squared_jump, axis=0)
    for item in stats.communities:
        destination = movement["communities"][item.name]
        destination["accepted"] += np.asarray([np.count_nonzero(item.accepted)])
        destination["attempted"] += np.asarray([item.accepted.size])
        destination["jump_sum"] += np.asarray(
            [np.sum(item.prior_standardized_squared_jump)]
        )
    for name, squared_jump, predictor_error in stats.structural:
        destination = movement["structural"][name]
        destination["updates"] += 1
        destination["jump_sum"] += squared_jump
        destination["maximum_error"] = np.maximum(
            destination["maximum_error"], predictor_error
        )


def _movement_record(movement: Mapping[str, Any]) -> dict[str, Any]:
    return {
        family: {
            name: {metric: np.asarray(value) for metric, value in values.items()}
            for name, values in groups.items()
        }
        for family, groups in movement.items()
    }


def _movement_from_record(
    compiled: CompiledFactorGraph,
    communities: Sequence[GraphCommunity],
    record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    output = _empty_movement(compiled, communities)
    if record is None:
        return output
    for family in ("fixed", "terms", "communities"):
        if set(record[family]) != set(output[family]):
            raise ValueError("checkpoint movement families do not match the graph")
        for name in output[family]:
            for metric in ("accepted", "attempted", "jump_sum"):
                value = np.asarray(record[family][name][metric])
                if value.shape != output[family][name][metric].shape:
                    raise ValueError(
                        "checkpoint movement shape does not match the graph"
                    )
                output[family][name][metric] = value.copy()
    if set(record["structural"]) != set(output["structural"]):
        raise ValueError("checkpoint structural movement does not match the graph")
    for name in output["structural"]:
        for metric in ("updates", "jump_sum", "maximum_error"):
            value = np.asarray(record["structural"][name][metric])
            if value.shape != (1,):
                raise ValueError("checkpoint structural movement has the wrong shape")
            output["structural"][name][metric] = value.copy()
    return output


def _summaries(
    movement: Mapping[str, Mapping[str, Mapping[str, Array]]],
) -> tuple[
    dict[str, AcceptanceSummary],
    dict[str, AcceptanceSummary],
    dict[str, AcceptanceSummary],
]:
    families: list[dict[str, AcceptanceSummary]] = []
    for family in ("fixed", "terms", "communities"):
        result: dict[str, AcceptanceSummary] = {}
        for name, values in movement[family].items():
            attempted = np.asarray(values["attempted"], dtype=np.int64)
            if not np.any(attempted):
                continue
            result[name] = AcceptanceSummary(
                np.asarray(values["accepted"], dtype=np.int64),
                attempted,
                np.divide(
                    values["jump_sum"],
                    attempted,
                    out=np.zeros_like(values["jump_sum"], dtype=float),
                    where=attempted > 0,
                ),
            )
        families.append(result)
    return families[0], families[1], families[2]


def _structural_summaries(
    movement: Mapping[str, Mapping[str, Mapping[str, Array]]],
) -> dict[str, StructuralMovementSummary]:
    result: dict[str, StructuralMovementSummary] = {}
    for name, values in movement["structural"].items():
        updates = int(np.asarray(values["updates"])[0])
        if updates == 0:
            continue
        result[name] = StructuralMovementSummary(
            updates,
            float(np.asarray(values["jump_sum"])[0]) / updates,
            float(np.asarray(values["maximum_error"])[0]),
        )
    return result


def _state_record(state: GraphState) -> dict[str, Array]:
    return {
        "fixed_values": state.fixed_values,
        "effect_values": state.effect_values,
        "covariance_parameters": state.covariance_parameters,
        "predictors": state.predictors,
        "factor_log_likelihood": state.factor_log_likelihood,
    }


def _state_digest(state: GraphState) -> str:
    """Bind cached state arrays independently of the archive container."""

    hasher = sha256()
    for value in _state_record(state).values():
        array = np.ascontiguousarray(value)
        hasher.update(array.dtype.str.encode())
        hasher.update(str(array.shape).encode())
        hasher.update(array.view(np.uint8))
    return hasher.hexdigest()


def _state_from_record(record: Mapping[str, Any]) -> GraphState:
    return GraphState(
        np.asarray(record["fixed_values"]),
        np.asarray(record["effect_values"]),
        np.asarray(record["covariance_parameters"]),
        np.asarray(record["predictors"]),
        np.asarray(record["factor_log_likelihood"]),
    )


def _checkpoint(
    path: Path | None,
    *,
    fingerprint: str,
    phase: str,
    warmup_completed: int,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    fixed_scales: Mapping[str, float],
    term_scales: Mapping[str, Array],
    community_scales: Mapping[str, float],
    flat_fixed: Array,
    flat_effects: Array,
    flat_covariance: Array,
    log_likelihood: Array,
    predictor_draws: Array | None,
    predictor_sum: Array,
    predictor_sumsq: Array,
    movement: Mapping[str, Any],
    total_cost: GraphLikelihoodCost,
    factor_cost: Mapping[str, GraphLikelihoodCost],
    evaluator_cost: Mapping[str, GraphLikelihoodCost],
    kernel_cost: Mapping[str, GraphLikelihoodCost],
    stage_cost: Mapping[str, GraphLikelihoodCost],
    wall_seconds: float,
    guide: QuadraticGuide | MixtureGuide | None,
    scale_history: Sequence[Array],
    scale_probabilities: Mapping[str, Array],
    transport_tuning: Mapping[str, Mapping[str, float | int]],
    discovery: Mapping[str, Any] | None = None,
) -> None:
    if path is None:
        return
    record: dict[str, Any] = {
        "schema": _CHECKPOINT_SCHEMA,
        "fingerprint": fingerprint,
        "phase": phase,
        "warmup_completed": warmup_completed,
        "state": _state_record(state),
        "state_digest": _state_digest(state),
        "rng_states": tuple(rng.bit_generator.state for rng in rngs),
        "fixed_scales": dict(fixed_scales),
        "term_scales": dict(term_scales),
        "community_scales": dict(community_scales),
        "quadratic_guide": None if guide is None else guide.to_record(),
        "scale_history": tuple(scale_history),
        "scale_probabilities": dict(scale_probabilities),
        "transport_tuning": {
            name: dict(values) for name, values in transport_tuning.items()
        },
        "draws": {
            "fixed": flat_fixed,
            "effects": flat_effects,
            "covariance": flat_covariance,
            "log_likelihood": log_likelihood,
            "predictors": predictor_draws,
        },
        "predictor_sum": predictor_sum,
        "predictor_sumsq": predictor_sumsq,
        "movement": _movement_record(movement),
        "cost": total_cost.to_record(),
        "factor_cost": _cost_records(factor_cost),
        "evaluator_cost": _cost_records(evaluator_cost),
        "kernel_cost": _cost_records(kernel_cost),
        "stage_cost": _cost_records(stage_cost),
        "wall_seconds": wall_seconds,
    }
    if discovery is not None:
        record["discovery"] = dict(discovery)
    record["checkpoint_digest"] = record_digest(record)
    save_record(path, record)


def _named_result(
    compiled: CompiledFactorGraph,
    fixed: Array,
    effects: Array,
    covariance: Array,
) -> tuple[dict[str, Array], dict[str, Array], dict[str, TermHierarchyDraws]]:
    fixed.setflags(write=False)
    effects.setflags(write=False)
    covariance.setflags(write=False)
    fixed_draws = {
        block.name: fixed[..., block.coefficient_slice]
        for block in compiled.fixed_blocks
    }
    effect_draws = {
        term.name: effects[..., term.effect_slice].reshape(
            effects.shape[0], effects.shape[1], term.levels, term.dimension
        )
        for term in compiled.terms
    }
    hierarchy: dict[str, TermHierarchyDraws] = {}
    for term in compiled.terms:
        packed = covariance[..., term.covariance_slice]
        hierarchy[term.name] = TermHierarchyDraws(
            packed, term.dimension, _take_ownership=True
        )
    return fixed_draws, effect_draws, hierarchy


def sample_mcmc(
    model: FactorGraphModel | CompiledFactorGraph | HuangWandModel,
    iterations: int,
    *,
    chains: int = 3,
    warmup: int = 100,
    seed: int = 20260812,
    adapt: bool = True,
    target_acceptance: float = 0.35,
    use_structural_routes: bool = True,
    proposal: str = "prior",
    guide_components: int = 1,
    scale_selection: str = "uniform",
    diagonal_warmup: bool = False,
    population_sweeps: int = 0,
    joint_nullspace: bool = False,
    interweave: str = "none",
    covariance_transport: str = "none",
    fixed_scales: Mapping[str, float] | None = None,
    term_scales: Mapping[str, float | Sequence[float]] | None = None,
    communities: Sequence[GraphCommunity] | None = None,
    maximum_community_dimension: int | None = None,
    community_scales: float | Mapping[str, float] | None = None,
    covariance_scans: int = 1,
    maximum_initialization_attempts: int = 64,
    workers: int | None = None,
    store_predictors: bool = False,
    checkpoint: str | Path | None = None,
    checkpoint_every: int = 1000,
    checkpoint_target_id: str | None = None,
    resume: bool = False,
) -> GraphMCMCResult:
    """Run target-invariant MCMC after discarded warm-up on an additive factor graph.

    Proposal scales adapt only during discarded warm-up and are then frozen.
    ``iterations`` is the desired total retained length when resuming.
    ``diagonal_warmup`` starts at the calibrated diagonal covariance and holds
    it for the first half of warm-up before releasing the full HW hierarchy.
    ``population_sweeps`` adds that explicit budget of held-group GESS
    construction before ordinary warm-up; zero keeps chain initialization.
    Geometry diagnostics do not stop construction or reject a finite handoff.
    """

    if (
        not isinstance(iterations, Integral)
        or isinstance(iterations, (bool, np.bool_))
        or iterations < 1
    ):
        raise ValueError("iterations must be a positive integer")
    iterations = int(iterations)
    if (
        not isinstance(chains, Integral)
        or isinstance(chains, (bool, np.bool_))
        or chains < 1
    ):
        raise ValueError("chains must be a positive integer")
    chains = int(chains)
    if (
        not isinstance(warmup, Integral)
        or isinstance(warmup, (bool, np.bool_))
        or warmup < 0
    ):
        raise ValueError("warmup must be a nonnegative integer")
    warmup = int(warmup)
    if not isinstance(seed, Integral) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    for name, value in (
        ("adapt", adapt),
        ("use_structural_routes", use_structural_routes),
        ("joint_nullspace", joint_nullspace),
        ("store_predictors", store_predictors),
        ("resume", resume),
    ):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be boolean")
    adapt = bool(adapt)
    use_structural_routes = bool(use_structural_routes)
    store_predictors = bool(store_predictors)
    resume = bool(resume)
    if (
        not isinstance(covariance_scans, Integral)
        or isinstance(covariance_scans, (bool, np.bool_))
        or covariance_scans < 1
    ):
        raise ValueError("covariance_scans must be a positive integer")
    covariance_scans = int(covariance_scans)
    if (
        not isinstance(checkpoint_every, Integral)
        or isinstance(checkpoint_every, (bool, np.bool_))
        or checkpoint_every < 1
    ):
        raise ValueError("checkpoint_every must be a positive integer")
    checkpoint_every = int(checkpoint_every)
    if (
        not isinstance(maximum_initialization_attempts, Integral)
        or isinstance(maximum_initialization_attempts, (bool, np.bool_))
        or maximum_initialization_attempts < 1
    ):
        raise ValueError("maximum_initialization_attempts must be a positive integer")
    maximum_initialization_attempts = int(maximum_initialization_attempts)
    if not np.isfinite(target_acceptance) or not 0.0 < target_acceptance < 1.0:
        raise ValueError("target_acceptance must lie in (0, 1)")
    if workers is not None and (
        not isinstance(workers, Integral)
        or isinstance(workers, (bool, np.bool_))
        or workers < 1
    ):
        raise ValueError("workers must be None or a positive integer")
    if workers is not None:
        workers = int(workers)
    if interweave not in ("none", "location", "scales", "both"):
        raise ValueError("interweave must be none, location, scales, or both")
    if proposal not in (
        "prior",
        "quadratic",
        "quadratic_joint",
        "quadratic_rw",
        "quadratic_t",
    ):
        raise ValueError(
            "proposal must be prior, quadratic, quadratic_joint, quadratic_rw, or quadratic_t"
        )
    if proposal != "prior" and warmup < 2:
        raise ValueError("quadratic construction requires at least two warm-up sweeps")
    if (
        not isinstance(guide_components, Integral)
        or isinstance(guide_components, (bool, np.bool_))
        or not 1 <= guide_components <= chains
        or (guide_components > 1 and proposal != "quadratic_t")
    ):
        raise ValueError(
            "guide_components must be between one and chains; mixtures require quadratic_t"
        )
    guide_components = int(guide_components)
    if not isinstance(diagonal_warmup, (bool, np.bool_)):
        raise TypeError("diagonal_warmup must be boolean")
    if diagonal_warmup and warmup < 2:
        raise ValueError("diagonal_warmup requires at least two warm-up sweeps")
    covariance_start = warmup // 2 if diagonal_warmup else 0
    if scale_selection not in ("uniform", "warmup"):
        raise ValueError("scale_selection must be uniform or warmup")
    if scale_selection == "warmup" and (
        warmup - covariance_start < 6
        or chains < 2
        or interweave not in ("scales", "both")
        or covariance_transport not in ("none", "scale", "hamiltonian")
    ):
        raise ValueError(
            "warmup scale selection needs at least six covariance warm-up sweeps, two chains, "
            "and scalar scale interweaving"
        )
    if covariance_transport not in ("none", "scale", "hamiltonian"):
        raise ValueError("covariance_transport must be none, scale, or hamiltonian")
    if covariance_transport != "none" and (
        proposal not in ("quadratic", "quadratic_rw", "quadratic_t")
        or interweave not in ("scales", "both")
    ):
        raise ValueError(
            "covariance_transport requires conditional quadratic geometry "
            "and scale interweaving"
        )
    compiled = compile_factor_graph(model)
    if (
        not isinstance(population_sweeps, Integral)
        or isinstance(population_sweeps, (bool, np.bool_))
        or population_sweeps < 0
    ):
        raise ValueError("population_sweeps must be a nonnegative integer")
    population_sweeps = int(population_sweeps)
    if population_sweeps and (
        proposal != "quadratic_t"
        or diagonal_warmup
        or not use_structural_routes
        or compiled.nested_routes
        or communities
        or maximum_community_dimension is not None
    ):
        raise ValueError(
            "population discovery requires ordinary structural Student term waves and full covariance"
        )
    if scale_selection == "warmup" and not compiled.terms:
        raise ValueError("warmup scale selection requires a random-effect term")
    guide_mode = {"quadratic_rw": "random_walk", "quadratic_t": "student_t"}.get(
        proposal, "pcn"
    )
    path = None if checkpoint is None else Path(checkpoint)
    if checkpoint_target_id is not None and (
        not isinstance(checkpoint_target_id, str) or not checkpoint_target_id
    ):
        raise ValueError("checkpoint_target_id must be None or a nonempty string")
    if (
        path is not None
        and compiled.model.target_id is None
        and checkpoint_target_id is None
    ):
        raise ValueError(
            "checkpointing opaque likelihoods requires model.target_id or checkpoint_target_id"
        )
    if resume and (path is None or not path.is_file()):
        raise FileNotFoundError("resume requires an existing checkpoint")
    if not resume and path is not None and path.exists():
        raise FileExistsError("checkpoint already exists; pass resume=True")
    scales_fixed, scales_term = _initial_scales(compiled, fixed_scales, term_scales)
    community_blocks, scales_community = _resolve_communities(
        compiled,
        communities,
        maximum_community_dimension,
        community_scales,
    )
    community_plan = (
        prepare_communities(compiled, community_blocks) if community_blocks else None
    )
    if community_blocks and term_scales is not None:
        raise ValueError(
            "term_scales is inactive with community blocks; use community_scales"
        )
    if community_blocks and use_structural_routes and compiled.nested_routes:
        raise ValueError(
            "community blocks and strict nested routes cannot be active together"
        )
    if proposal != "prior" and (
        community_blocks or (use_structural_routes and compiled.nested_routes)
    ):
        raise ValueError("quadratic proposals currently require ordinary term waves")
    if joint_nullspace and (
        not use_structural_routes
        or compiled.nested_routes
        or proposal == "quadratic_joint"
    ):
        raise ValueError(
            "joint_nullspace requires structural term waves without strict nesting"
        )
    if interweave != "none" and (
        compiled.nested_routes or community_blocks or proposal == "quadratic_joint"
    ):
        raise ValueError(
            "interweaving currently requires ordinary term waves without strict nesting"
        )
    nullspace_plan = prepare_nullspace(compiled) if joint_nullspace else None
    settings = {
        "engine": "factor-graph-pcn-v2",
        "proposal": proposal,
        "guide_components": guide_components,
        "scale_selection": scale_selection,
        "diagonal_warmup": bool(diagonal_warmup),
        "joint_nullspace": bool(joint_nullspace),
        "interweave": interweave,
        "covariance_transport": covariance_transport,
        "chains": chains,
        "warmup": warmup,
        "adapt": bool(adapt),
        "target_acceptance": float(target_acceptance),
        "use_structural_routes": bool(use_structural_routes),
        "covariance_scans": covariance_scans,
        "store_predictors": bool(store_predictors),
        "checkpoint_target_id": checkpoint_target_id,
        "initial_fixed_scales": dict(scales_fixed),
        "initial_term_scales": {
            name: np.asarray(value).tolist() for name, value in scales_term.items()
        },
        "communities": [(item.name, item.term_levels) for item in community_blocks],
        "initial_community_scales": dict(scales_community),
    }
    if guide_components > 1:
        settings["guide_mixture_kernel"] = "independent_jumps"
    if covariance_transport != "none":
        settings["scale_transport_kernel"] = "gaussian_slice"
    if covariance_transport == "hamiltonian":
        settings["hamiltonian_kernel"] = "likelihood_marginal"
        settings["hamiltonian_schedule"] = "supplement_scalar"
    if population_sweeps:
        settings["population_sweeps"] = population_sweeps
    fingerprint = compiled.fingerprint(settings)
    scorer = FactorGraphScorer(compiled)
    legacy = model if isinstance(model, HuangWandModel) else None
    start = perf_counter()

    base_cost = GraphLikelihoodCost.zero()
    base_factor: dict[str, GraphLikelihoodCost] = {}
    base_evaluator: dict[str, GraphLikelihoodCost] = {}
    base_kernel: dict[str, GraphLikelihoodCost] = {}
    base_stage: dict[str, GraphLikelihoodCost] = {}
    base_wall_seconds = 0.0
    movement = _empty_movement(compiled, community_blocks)
    guide = None
    discovery = None
    if population_sweeps:
        from .graph_discovery import population_size

        discovery = {
            "members": population_size(compiled, chains),
            "sweeps": 0,
            "completed": False,
            "budget": population_sweeps,
            "log_likelihood_trace": (),
            "reference_fits": 0,
            "reference_fit_seconds": 0.0,
            "bracket_steps": 0,
        }
    scale_history: deque[Array] = deque(maxlen=512)
    scale_probabilities: dict[str, Array] = {}
    transport_tuning = _initial_transport_tuning(compiled, covariance_transport)
    warmup_completed = 0
    retained_count = 0
    flat_fixed = np.empty((chains, iterations, compiled.fixed_dimension))
    flat_effects = np.empty((chains, iterations, compiled.effect_dimension))
    flat_covariance = np.empty((chains, iterations, compiled.covariance_dimension))
    log_likelihood = np.empty((chains, iterations, compiled.factor_count))
    stored_predictors = (
        np.empty(
            (
                chains,
                iterations,
                compiled.factor_count,
                compiled.response_count,
            )
        )
        if store_predictors
        else None
    )
    predictor_sum = np.zeros((chains, compiled.factor_count, compiled.response_count))
    predictor_sumsq = np.zeros_like(predictor_sum)
    worker_count = (
        min(32, len(compiled.model.evaluators)) if workers is None else workers
    )
    with ThreadPoolExecutor(max_workers=max(1, worker_count)) as pool:
        executor = pool if worker_count > 1 else None
        if resume:
            assert path is not None
            stored = load_record(path)
            if stored.get("schema") != _CHECKPOINT_SCHEMA:
                raise ValueError("unsupported graph checkpoint schema")
            stored_digest = stored.get("checkpoint_digest")
            unsigned_record = dict(stored)
            unsigned_record.pop("checkpoint_digest", None)
            if not isinstance(stored_digest, str) or stored_digest != record_digest(
                unsigned_record
            ):
                raise ValueError("checkpoint record fails its integrity digest")
            if stored.get("fingerprint") != fingerprint:
                raise ValueError(
                    "checkpoint model or sampler fingerprint does not match"
                )
            state = _state_from_record(stored["state"])
            if stored.get("state_digest") != _state_digest(state):
                raise ValueError("checkpoint state arrays fail their integrity digest")
            if discovery is not None:
                saved_discovery = stored["discovery"]
                if saved_discovery["members"] != discovery["members"]:
                    raise ValueError("checkpoint discovery population size differs")
                discovery = dict(saved_discovery)
                if discovery.get("failure"):
                    raise ValueError(
                        "the population checkpoint records a failed construction"
                    )
                if (stored["phase"] == "construction") != (not discovery["completed"]):
                    raise ValueError("checkpoint discovery phase is inconsistent")
                if (
                    not isinstance(discovery["sweeps"], Integral)
                    or not 0 <= discovery["sweeps"] <= population_sweeps
                    or discovery["budget"] != population_sweeps
                    or len(discovery["log_likelihood_trace"]) != discovery["sweeps"]
                    or (
                        discovery["completed"]
                        and discovery["sweeps"] != population_sweeps
                    )
                ):
                    raise ValueError("checkpoint discovery budget is inconsistent")
            expected_chains = (
                discovery["members"]
                if discovery is not None and not discovery["completed"]
                else chains
            )
            if state.fixed_values.shape[0] != expected_chains:
                raise ValueError("checkpoint chain count does not match")
            rngs = _restore_rngs(stored["rng_states"])
            if len(rngs) != expected_chains:
                raise ValueError("checkpoint random stream count does not match")
            warmup_completed = int(stored["warmup_completed"])
            saved_transport = stored.get("transport_tuning", {})
            if set(saved_transport) != set(transport_tuning):
                raise ValueError("checkpoint transport tuning does not match the graph")
            for name, defaults in transport_tuning.items():
                values = dict(saved_transport[name])
                if set(values) != set(defaults):
                    raise ValueError("checkpoint transport tuning fields are invalid")
                for key, value in values.items():
                    if key == "step_size":
                        valid = np.isfinite(value) and 1e-5 <= value <= 0.5
                    elif key.endswith("_sum"):
                        valid = np.isfinite(value) and value >= 0
                    else:
                        valid = isinstance(value, Integral) and value >= 0
                    if not valid:
                        raise ValueError("checkpoint transport tuning value is invalid")
                for stage in ("warmup", "production"):
                    if (
                        values[f"{stage}_scalar_accepted"]
                        > values[f"{stage}_scalar_attempted"]
                        or values[f"{stage}_scalar_attempted"]
                        != chains * values[f"{stage}_scalar_updates"]
                        or values[f"{stage}_scalar_density_evaluations"]
                        < values[f"{stage}_scalar_attempted"]
                    ):
                        raise ValueError(
                            "checkpoint scalar transport counts are inconsistent"
                        )
                    if covariance_transport != "hamiltonian":
                        continue
                    if (
                        values[f"{stage}_accepted"] + values[f"{stage}_invalid"]
                        > values[f"{stage}_attempted"]
                        or values[f"{stage}_attempted"]
                        != chains * values[f"{stage}_updates"]
                        or values[f"{stage}_scored"] + values[f"{stage}_invalid"]
                        != values[f"{stage}_attempted"]
                        or values[f"{stage}_unsupported"] > values[f"{stage}_scored"]
                        or any(
                            values[f"{stage}_{label}_acceptance_sum"]
                            > values[f"{stage}_scored"] + 1e-8
                            for label in ("proxy", "residual", "corrected")
                        )
                    ):
                        raise ValueError("checkpoint transport counts are inconsistent")
                transport_tuning[name] = values
            guide_record = stored["quadratic_guide"]
            if guide_record is None:
                guide = None
            elif "components" in guide_record:
                guide = MixtureGuide(
                    tuple(
                        QuadraticGuide.from_record(child)
                        for child in guide_record["components"]
                    )
                )
                if (
                    len(guide.components) != guide_components
                    or guide_record["mode"] != "student_t"
                    or guide_record.get("mixture_kernel") != "independent_jumps"
                ):
                    raise ValueError(
                        "checkpoint mixture components do not match proposal"
                    )
            else:
                guide = QuadraticGuide.from_record(guide_record)
                if guide_components != 1:
                    raise ValueError(
                        "checkpoint mixture components do not match proposal"
                    )
            saved_scales = stored["scale_history"]
            expected_scales = (
                min(max(warmup_completed - covariance_start, 0), 512)
                if scale_selection == "warmup" and warmup_completed < warmup
                else 0
            )
            if len(saved_scales) != expected_scales:
                raise ValueError("checkpoint scale history length is inconsistent")
            scale_dimension = sum(term.dimension for term in compiled.terms)
            for values in saved_scales:
                values = np.asarray(values)
                if values.shape != (chains, scale_dimension) or not np.all(
                    np.isfinite(values)
                ):
                    raise ValueError("checkpoint scale history is invalid")
                scale_history.append(values.copy())
            scale_probabilities = {
                name: np.asarray(values).copy()
                for name, values in stored["scale_probabilities"].items()
            }
            expected_names = (
                {term.name for term in compiled.terms}
                if scale_selection == "warmup" and warmup_completed == warmup
                else set()
            )
            if set(scale_probabilities) != expected_names:
                raise ValueError("checkpoint scale probabilities are inconsistent")
            for term in compiled.terms:
                if term.name in scale_probabilities:
                    values = scale_probabilities[term.name]
                    if (
                        values.shape != (term.dimension,)
                        or not np.all(np.isfinite(values))
                        or np.any(values <= 0.0)
                        or not np.isclose(values.sum(), 1.0, rtol=0.0, atol=1e-12)
                    ):
                        raise ValueError("checkpoint scale probabilities are invalid")
            if guide is not None and guide.mode != guide_mode:
                raise ValueError(
                    "checkpoint quadratic guide mode does not match proposal"
                )
            scales_fixed = {
                name: float(value) for name, value in stored["fixed_scales"].items()
            }
            scales_term = {
                name: np.asarray(value, dtype=float)
                for name, value in stored["term_scales"].items()
            }
            scales_community = {
                name: float(value)
                for name, value in stored.get("community_scales", {}).items()
            }
            draws = stored["draws"]
            saved_fixed = np.asarray(draws["fixed"])
            saved_effects = np.asarray(draws["effects"])
            saved_covariance = np.asarray(draws["covariance"])
            saved_logs = np.asarray(draws["log_likelihood"])
            saved_count = (
                int(saved_logs.shape[1])
                if saved_logs.ndim == 3 and saved_logs.shape[0] == chains
                else -1
            )
            histories_match = (
                saved_fixed.shape == (chains, saved_count, compiled.fixed_dimension)
                and saved_effects.shape
                == (chains, saved_count, compiled.effect_dimension)
                and saved_covariance.shape
                == (chains, saved_count, compiled.covariance_dimension)
                and saved_logs.shape == (chains, saved_count, compiled.factor_count)
            )
            if saved_count < 0 or not histories_match:
                raise ValueError("checkpoint retained draws do not match the graph")
            if saved_count > iterations:
                raise ValueError(
                    "iterations is shorter than the retained checkpoint history"
                )
            retained_count = saved_count
            flat_fixed[:, :retained_count] = saved_fixed
            flat_effects[:, :retained_count] = saved_effects
            flat_covariance[:, :retained_count] = saved_covariance
            log_likelihood[:, :retained_count] = saved_logs
            if store_predictors:
                saved_predictors = np.asarray(draws["predictors"])
                if saved_predictors.shape != (
                    chains,
                    saved_count,
                    compiled.factor_count,
                    compiled.response_count,
                ):
                    raise ValueError(
                        "checkpoint predictor draws do not match the graph"
                    )
                assert stored_predictors is not None
                stored_predictors[:, :retained_count] = saved_predictors
            predictor_sum = np.asarray(stored["predictor_sum"], dtype=float)
            predictor_sumsq = np.asarray(stored["predictor_sumsq"], dtype=float)
            predictor_moment_shape = (
                chains,
                compiled.factor_count,
                compiled.response_count,
            )
            if (
                predictor_sum.shape != predictor_moment_shape
                or predictor_sumsq.shape != predictor_moment_shape
            ):
                raise ValueError("checkpoint predictor moments do not match the graph")
            movement = _movement_from_record(
                compiled, community_blocks, stored.get("movement")
            )
            base_cost = GraphLikelihoodCost.from_record(stored["cost"])
            base_factor = _cost_map(stored.get("factor_cost"))
            base_evaluator = _cost_map(stored.get("evaluator_cost"))
            base_kernel = _cost_map(stored.get("kernel_cost"))
            base_stage = _cost_map(stored.get("stage_cost"))
            base_wall_seconds = float(stored["wall_seconds"])
            if not np.isfinite(base_wall_seconds) or base_wall_seconds < 0.0:
                raise ValueError("checkpoint wall time is invalid")
            rebuilt = compiled.build_predictors(state.fixed_values, state.effect_values)
            if not np.allclose(rebuilt, state.predictors, rtol=1e-12, atol=1e-12):
                raise ValueError(
                    "checkpoint predictor cache does not match its parameters"
                )
            all_factors = np.arange(compiled.factor_count, dtype=np.int64)
            rescored = scorer.score_factors(
                all_factors,
                state.predictors,
                kernel="resume_check",
                stage="resume",
                executor=executor,
            )
            if not np.array_equal(rescored, state.factor_log_likelihood):
                raise ValueError(
                    "checkpoint likelihood cache does not match the supplied target"
                )
            del saved_fixed, saved_effects, saved_covariance, saved_logs, draws
            if store_predictors:
                del saved_predictors
            del unsigned_record, stored
        else:
            rngs = _spawn_rngs(
                seed, chains if discovery is None else discovery["members"]
            )
            try:
                state = initialize(
                    compiled,
                    scorer,
                    rngs,
                    maximum_attempts=maximum_initialization_attempts,
                    diagonal_covariance=diagonal_warmup,
                    executor=executor,
                )
            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as error:
                if discovery is not None and path is not None:
                    save_record(
                        path.with_name("discovery-failure.npz"),
                        {
                            "fingerprint": fingerprint,
                            "failure": str(error),
                            "phase": "initialization",
                            "exact_cost": True,
                            "cost": scorer.cost.to_record(),
                            "factor_cost": _cost_records(scorer.cost_by_factor),
                            "kernel_cost": _cost_records(scorer.cost_by_kernel),
                            "stage_cost": _cost_records(scorer.cost_by_stage),
                        },
                    )
                raise

        def save_checkpoint(phase):
            _checkpoint(
                path,
                fingerprint=fingerprint,
                phase=phase,
                guide=guide,
                discovery=discovery,
                scale_history=scale_history,
                scale_probabilities=scale_probabilities,
                transport_tuning=transport_tuning,
                warmup_completed=warmup_completed,
                state=state,
                rngs=rngs,
                fixed_scales=scales_fixed,
                term_scales=scales_term,
                community_scales=scales_community,
                flat_fixed=flat_fixed[:, :retained_count],
                flat_effects=flat_effects[:, :retained_count],
                flat_covariance=flat_covariance[:, :retained_count],
                log_likelihood=log_likelihood[:, :retained_count],
                predictor_draws=(
                    None
                    if stored_predictors is None
                    else stored_predictors[:, :retained_count]
                ),
                predictor_sum=predictor_sum,
                predictor_sumsq=predictor_sumsq,
                movement=movement,
                total_cost=base_cost + scorer.cost,
                factor_cost=_merge_cost_maps(base_factor, scorer.cost_by_factor),
                evaluator_cost=_merge_cost_maps(
                    base_evaluator, scorer.cost_by_evaluator
                ),
                kernel_cost=_merge_cost_maps(base_kernel, scorer.cost_by_kernel),
                stage_cost=_merge_cost_maps(base_stage, scorer.cost_by_stage),
                wall_seconds=base_wall_seconds + perf_counter() - start,
            )

        if discovery is not None and not discovery["completed"]:
            from .graph_discovery import population_sweep, reduce_population

            if discovery["sweeps"] == 0:
                save_checkpoint("construction")
            try:
                while discovery["sweeps"] < population_sweeps:
                    state, population_stats = population_sweep(
                        compiled, scorer, state, rngs, executor
                    )
                    discovery["sweeps"] += 1
                    discovery["reference_fits"] += population_stats["reference_fits"]
                    discovery["reference_fit_seconds"] += population_stats[
                        "reference_fit_seconds"
                    ]
                    discovery["bracket_steps"] += sum(
                        int(np.sum(value))
                        for value in population_stats["bracket_steps"].values()
                    )
                    total_logs = state.factor_log_likelihood.sum(axis=1)
                    discovery["log_likelihood_trace"] += (
                        (
                            float(np.min(total_logs)),
                            float(np.median(total_logs)),
                            float(np.max(total_logs)),
                        ),
                    )
                    if discovery["sweeps"] % 25 == 0:
                        save_checkpoint("construction")
                if guide is None:
                    guide = fit_quadratic(
                        compiled,
                        scorer,
                        state,
                        executor,
                        mode=guide_mode,
                        components=guide_components,
                    )
                    # Resume reuses all paid probes, including a non-round budget.
                    save_checkpoint("construction")
                selected = reduce_population(compiled, state, rngs, guide, chains)
            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as error:
                discovery["failure"] = str(error)
                save_checkpoint("construction")
                raise
            state, rngs, selection = selected
            discovery.update(selection)
            discovery["completed"] = True
            if adapt:
                scales_fixed = {name: 0.5 for name in scales_fixed}
                scales_term = {
                    name: np.full_like(value, 0.5)
                    for name, value in scales_term.items()
                }
            save_checkpoint("warmup")

        for warmup_index in range(warmup_completed, warmup):
            if proposal != "prior" and guide is None and warmup_index >= warmup // 2:
                guide = fit_quadratic(
                    compiled,
                    scorer,
                    state,
                    executor,
                    mode=guide_mode,
                    components=guide_components,
                )
                # The new reference has different units; warm up its scales afresh.
                if adapt:
                    scales_fixed = {name: 0.5 for name in scales_fixed}
                    scales_term = {
                        name: np.full_like(value, 0.5)
                        for name, value in scales_term.items()
                    }
            state, stats = _graph_transition(
                compiled,
                scorer,
                state,
                rngs,
                fixed_scales=scales_fixed,
                term_scales=scales_term,
                covariance_scans=(
                    covariance_scans if warmup_index >= covariance_start else 0
                ),
                stage="warmup",
                executor=executor,
                use_structural_routes=use_structural_routes,
                communities=community_blocks,
                community_plan=community_plan,
                community_scales=scales_community,
                guide=guide,
                joint=proposal == "quadratic_joint",
                nullspace_plan=nullspace_plan,
                interweave=interweave,
                covariance_transport=covariance_transport,
                transport_tuning=transport_tuning,
                adapt_transport=adapt,
                sweep=warmup_index,
            )
            if adapt:
                step = (warmup_index + 1.0) ** -0.6
                for item in stats.fixed_blocks:
                    updated = _adapt_scale(
                        np.asarray([scales_fixed[item.name]]),
                        np.asarray([np.mean(item.accepted)]),
                        target_acceptance,
                        step,
                    )
                    scales_fixed[item.name] = float(updated[0])
                for item in stats.random_terms:
                    scales_term[item.name] = _adapt_scale(
                        scales_term[item.name],
                        np.mean(item.accepted, axis=0),
                        target_acceptance,
                        step,
                    )
                for item in stats.communities:
                    updated = _adapt_scale(
                        np.asarray([scales_community[item.name]]),
                        np.asarray([np.mean(item.accepted)]),
                        target_acceptance,
                        step,
                    )
                    scales_community[item.name] = float(updated[0])
            warmup_completed = warmup_index + 1
            if scale_selection == "warmup" and warmup_index >= covariance_start:
                scale_history.append(
                    np.concatenate(
                        [
                            state.covariance_parameters[:, term.covariance_slice][
                                :, : term.dimension
                            ]
                            for term in compiled.terms
                        ],
                        axis=1,
                    )
                )
                if warmup_completed == warmup:
                    cloud = np.stack(scale_history, axis=1)
                    offset = 0
                    for term in compiled.terms:
                        scale_probabilities[term.name] = scale_selection_probabilities(
                            cloud[:, :, offset : offset + term.dimension]
                        )
                        offset += term.dimension
                    scale_history.clear()
            if path is not None and (
                warmup_completed % checkpoint_every == 0 or warmup_completed == warmup
            ):
                save_checkpoint("warmup")

        while retained_count < iterations:
            state, stats = _graph_transition(
                compiled,
                scorer,
                state,
                rngs,
                fixed_scales=scales_fixed,
                term_scales=scales_term,
                covariance_scans=covariance_scans,
                stage="production",
                scale_probabilities=scale_probabilities,
                transport_tuning=transport_tuning,
                executor=executor,
                use_structural_routes=use_structural_routes,
                communities=community_blocks,
                community_plan=community_plan,
                community_scales=scales_community,
                guide=guide,
                joint=proposal == "quadratic_joint",
                nullspace_plan=nullspace_plan,
                interweave=interweave,
                covariance_transport=covariance_transport,
                sweep=warmup + retained_count,
            )
            _accumulate_movement(movement, stats)
            flat_fixed[:, retained_count] = state.fixed_values
            flat_effects[:, retained_count] = state.effect_values
            flat_covariance[:, retained_count] = state.covariance_parameters
            log_likelihood[:, retained_count] = state.factor_log_likelihood
            if stored_predictors is not None:
                stored_predictors[:, retained_count] = state.predictors
            predictor_sum += state.predictors
            predictor_sumsq += np.square(state.predictors)
            retained_count += 1
            if (
                path is not None
                and retained_count < iterations
                and retained_count % checkpoint_every == 0
            ):
                save_checkpoint("production")

        total_cost = base_cost + scorer.cost
        factor_cost = _merge_cost_maps(base_factor, scorer.cost_by_factor)
        evaluator_cost = _merge_cost_maps(base_evaluator, scorer.cost_by_evaluator)
        kernel_cost = _merge_cost_maps(base_kernel, scorer.cost_by_kernel)
        stage_cost = _merge_cost_maps(base_stage, scorer.cost_by_stage)
        cumulative_wall_seconds = base_wall_seconds + perf_counter() - start
        save_checkpoint("complete")

    fixed_result, effect_result, hierarchy_result = _named_result(
        compiled, flat_fixed, flat_effects, flat_covariance
    )
    predictor_mean = predictor_sum / iterations
    predictor_variance = np.maximum(
        predictor_sumsq / iterations - np.square(predictor_mean), 0.0
    )
    log_likelihood.setflags(write=False)
    if stored_predictors is not None:
        stored_predictors.setflags(write=False)
    fixed_summary, term_summary, community_summary = _summaries(movement)
    structural_summary = _structural_summaries(movement)
    return GraphMCMCResult(
        fixed_result,
        effect_result,
        hierarchy_result,
        log_likelihood,
        predictor_mean,
        np.sqrt(predictor_variance),
        stored_predictors,
        fixed_summary,
        term_summary,
        community_summary,
        structural_summary,
        scales_fixed,
        scales_term,
        scales_community,
        community_blocks,
        total_cost,
        factor_cost,
        evaluator_cost,
        kernel_cost,
        stage_cost,
        compiled.model.response_names,
        compiled.factor_names,
        warmup,
        cumulative_wall_seconds,
        None if path is None else str(path),
        legacy,
        transport_diagnostics=transport_tuning,
        discovery_diagnostics={} if discovery is None else discovery,
        _take_ownership=True,
    )


__all__ = [
    "AcceptanceSummary",
    "GraphMCMCResult",
    "StructuralMovementSummary",
    "TermHierarchyDraws",
    "sample_mcmc",
]
