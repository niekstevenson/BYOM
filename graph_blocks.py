"""Optional exact joint blocks for compiled random-effect factor graphs.

Communities are built deterministically by heavy-edge coarsening of the
random-effect incidence graph.  Edge weights are the observation counts of
shared likelihood factors.  The transition itself does not depend on that
heuristic: any validated partition is updated with a joint proposal reversible
for its conditional Gaussian prior and one likelihood-ratio decision per chain.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from itertools import combinations
from numbers import Integral, Real

import numpy as np
from scipy.linalg import solve_triangular

from .factor_graph import CompiledFactorGraph, FactorGraphScorer, GraphLikelihoodCost
from .graph_kernel import (
    GraphState,
    _frozen_bool,
    _pcn_scale,
    _score_panel,
    _unpack_covariance,
    _validate_rngs,
    _validate_state,
)
from .model import Array, frozen

TermLevel = tuple[int, int]


def _frozen_int(values: Sequence[int] | np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class GraphCommunity:
    """A named set of random-effect ``(term index, level index)`` nodes."""

    name: str
    term_levels: tuple[TermLevel, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a graph community needs a nonempty name")
        normalized: list[TermLevel] = []
        for member in self.term_levels:
            if not isinstance(member, Sequence) or len(member) != 2:
                raise ValueError("community members must be (term, level) pairs")
            term, level = member
            if (
                not isinstance(term, Integral)
                or isinstance(term, (bool, np.bool_))
                or not isinstance(level, Integral)
                or isinstance(level, (bool, np.bool_))
                or term < 0
                or level < 0
            ):
                raise ValueError("community term and level indices must be nonnegative")
            normalized.append((int(term), int(level)))
        if not normalized:
            raise ValueError("a graph community cannot be empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("a graph community cannot repeat a term level")
        object.__setattr__(self, "term_levels", tuple(sorted(normalized)))


@dataclass(frozen=True, slots=True)
class CommunityStats:
    name: str
    accepted: np.ndarray
    prior_standardized_squared_jump: Array
    dimension: int
    incident_factor_count: int
    cost: GraphLikelihoodCost

    def __post_init__(self) -> None:
        object.__setattr__(self, "accepted", _frozen_bool(self.accepted))
        object.__setattr__(
            self,
            "prior_standardized_squared_jump",
            frozen(self.prior_standardized_squared_jump),
        )


@dataclass(frozen=True, slots=True)
class CommunitySweepStats:
    communities: tuple[CommunityStats, ...]
    cost: GraphLikelihoodCost


@dataclass(frozen=True, slots=True)
class _CommunityLayout:
    declaration: GraphCommunity
    flat_slices: tuple[slice, ...]
    dimension: int
    factor_indices: np.ndarray
    member_factor_positions: tuple[np.ndarray, ...]


@dataclass(frozen=True, slots=True)
class CommunityPlan:
    """A validated community partition with compiled incidence layouts."""

    communities: tuple[GraphCommunity, ...]
    _compiled: CompiledFactorGraph = field(repr=False, compare=False)
    _layouts: tuple[_CommunityLayout, ...] = field(repr=False, compare=False)


def _maximum_dimension(value: object) -> int:
    if (
        not isinstance(value, Integral)
        or isinstance(value, (bool, np.bool_))
        or value < 1
    ):
        raise ValueError("maximum_block_dimension must be a positive integer")
    return int(value)


def _member_factors(
    compiled: CompiledFactorGraph, term_index: int, level_index: int
) -> np.ndarray:
    """Return factors whose predictor can change with this term level."""

    term = compiled.terms[term_index]
    return np.asarray(term.level_factors[level_index], dtype=np.int64)


def _layout(
    compiled: CompiledFactorGraph, community: GraphCommunity
) -> _CommunityLayout:
    if not isinstance(community, GraphCommunity):
        raise TypeError("communities must contain GraphCommunity declarations")
    flat_slices: list[slice] = []
    factors: set[int] = set()
    dimension = 0
    for term_index, level_index in community.term_levels:
        if term_index >= len(compiled.terms):
            raise IndexError(
                f"community {community.name!r} has an unknown random term index"
            )
        term = compiled.terms[term_index]
        if level_index >= term.levels:
            raise IndexError(
                f"community {community.name!r} has an unknown level index for "
                f"term {term.name!r}"
            )
        begin = int(term.effect_slice.start) + level_index * term.dimension
        flat_slices.append(slice(begin, begin + term.dimension))
        dimension += term.dimension
        factors.update(
            int(value) for value in _member_factors(compiled, term_index, level_index)
        )
    factor_indices = _frozen_int(sorted(factors))
    member_factor_positions = tuple(
        _frozen_int(
            np.searchsorted(
                factor_indices,
                _member_factors(compiled, term_index, level_index),
            )
        )
        for term_index, level_index in community.term_levels
    )
    return _CommunityLayout(
        community,
        tuple(flat_slices),
        dimension,
        factor_indices,
        member_factor_positions,
    )


def prepare_communities(
    compiled: CompiledFactorGraph,
    communities: Sequence[GraphCommunity],
    *,
    maximum_block_dimension: int | None = None,
) -> CommunityPlan:
    """Validate and compile a community partition for repeated sweeps."""

    declarations = validate_communities(
        compiled,
        communities,
        maximum_block_dimension=maximum_block_dimension,
    )
    return CommunityPlan(
        declarations,
        compiled,
        tuple(_layout(compiled, item) for item in declarations),
    )


def validate_communities(
    compiled: CompiledFactorGraph,
    communities: Sequence[GraphCommunity],
    *,
    maximum_block_dimension: int | None = None,
) -> tuple[GraphCommunity, ...]:
    """Validate a complete, nonoverlapping partition of random-effect levels."""

    declarations = tuple(communities)
    if any(not isinstance(item, GraphCommunity) for item in declarations):
        raise TypeError("communities must contain GraphCommunity declarations")
    if len({item.name for item in declarations}) != len(declarations):
        raise ValueError("graph community names must be unique")
    maximum = (
        None
        if maximum_block_dimension is None
        else _maximum_dimension(maximum_block_dimension)
    )
    seen: set[TermLevel] = set()
    for community in declarations:
        layout = _layout(compiled, community)
        overlap = seen.intersection(community.term_levels)
        if overlap:
            raise ValueError(
                f"random-effect levels occur in multiple communities: {overlap}"
            )
        seen.update(community.term_levels)
        if maximum is not None and layout.dimension > maximum:
            raise ValueError(
                f"community {community.name!r} exceeds maximum_block_dimension"
            )
    expected = {
        (term.index, level) for term in compiled.terms for level in range(term.levels)
    }
    if seen != expected:
        missing = tuple(sorted(expected - seen))
        extra = tuple(sorted(seen - expected))
        raise ValueError(
            "communities must partition every random-effect level exactly once; "
            f"missing={missing}, extra={extra}"
        )
    return declarations


def build_random_effect_communities(
    compiled: CompiledFactorGraph,
    maximum_block_dimension: int,
) -> tuple[GraphCommunity, ...]:
    """Build deterministic observation-weighted communities under a size cap.

    Every random-effect level starts as one node.  Nodes sharing a likelihood
    factor receive an edge weighted by that factor's observation count.  Edges
    are considered from heaviest to lightest with stable index tie-breaking;
    their components are merged whenever the summed coefficient dimension fits
    in ``maximum_block_dimension``.  Thus every returned community is connected
    unless it is an isolated singleton.
    """

    maximum = _maximum_dimension(maximum_block_dimension)
    nodes = tuple(
        (term.index, level) for term in compiled.terms for level in range(term.levels)
    )
    if not nodes:
        return ()
    dimensions = np.asarray(
        [compiled.terms[term].dimension for term, _ in nodes], dtype=np.int64
    )
    if np.any(dimensions > maximum):
        offending = nodes[int(np.flatnonzero(dimensions > maximum)[0])]
        raise ValueError(
            f"random-effect node {offending} exceeds maximum_block_dimension"
        )

    node_index = {node: index for index, node in enumerate(nodes)}
    factor_nodes: list[list[int]] = [[] for _ in range(compiled.factor_count)]
    for node in nodes:
        index = node_index[node]
        for factor in _member_factors(compiled, *node):
            factor_nodes[int(factor)].append(index)

    weights: defaultdict[tuple[int, int], int] = defaultdict(int)
    for factor, members in enumerate(factor_nodes):
        if len(members) < 2:
            continue
        weight = compiled.model.factors[factor].observation_count
        for first, second in combinations(sorted(members), 2):
            weights[(first, second)] += weight

    parent = list(range(len(nodes)))
    component_dimension = [int(value) for value in dimensions]

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != index:
            following = parent[index]
            parent[index] = root
            index = following
        return root

    for (first, second), _weight in sorted(
        weights.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
    ):
        left = find(first)
        right = find(second)
        if left == right:
            continue
        if component_dimension[left] + component_dimension[right] > maximum:
            continue
        root, child = (left, right) if left < right else (right, left)
        parent[child] = root
        component_dimension[root] += component_dimension[child]

    groups: defaultdict[int, list[TermLevel]] = defaultdict(list)
    for index, node in enumerate(nodes):
        groups[find(index)].append(node)
    ordered_groups = sorted(
        (tuple(sorted(group)) for group in groups.values()), key=lambda group: group[0]
    )
    result = tuple(
        GraphCommunity(f"random-community-{index}", group)
        for index, group in enumerate(ordered_groups)
    )
    validate_communities(
        compiled, result, maximum_block_dimension=maximum_block_dimension
    )
    return result


def _community_pcn_inplace(
    compiled: CompiledFactorGraph,
    scorer: FactorGraphScorer,
    effects: np.ndarray,
    predictors: np.ndarray,
    factor_log_likelihood: np.ndarray,
    covariance_parameters: Array,
    rngs: tuple[np.random.Generator, ...],
    layout: _CommunityLayout,
    scale: float,
    stage: str,
    executor: Executor | None,
    choleskies: dict[tuple[int, int], Array],
) -> CommunityStats:
    before = scorer.cost
    chains = effects.shape[0]
    persistence = np.sqrt(1.0 - scale * scale)
    factor_indices = layout.factor_indices
    predictor_delta = np.zeros(
        (chains, factor_indices.size, compiled.response_dimension)
    )
    squared_jump = np.zeros(chains)
    candidates: list[Array] = []

    for member, flat_slice, positions in zip(
        layout.declaration.term_levels,
        layout.flat_slices,
        layout.member_factor_positions,
        strict=True,
    ):
        term_index, level_index = member
        term = compiled.terms[term_index]
        current = effects[:, flat_slice]
        candidate = np.empty_like(current)
        for chain, rng in enumerate(rngs):
            key = (chain, term_index)
            cholesky = choleskies.get(key)
            if cholesky is None:
                cholesky = _unpack_covariance(
                    covariance_parameters[chain, term.covariance_slice],
                    term.dimension,
                )
                choleskies[key] = cholesky
            candidate[chain] = persistence * current[chain] + scale * (
                cholesky @ rng.normal(size=term.dimension)
            )
            standardized = solve_triangular(
                cholesky,
                candidate[chain] - current[chain],
                lower=True,
                check_finite=False,
            )
            squared_jump[chain] += float(standardized @ standardized)
        candidates.append(candidate)
        incident, contribution = compiled.effect_delta(
            term_index, level_index, candidate - current
        )
        if len(incident) != len(positions):
            raise RuntimeError("prepared community incidence is inconsistent")
        predictor_delta[:, positions] += contribution

    proposed_predictors = predictors[:, factor_indices] + predictor_delta
    proposed_logs = _score_panel(
        scorer,
        factor_indices,
        proposed_predictors,
        kernel=f"community:{layout.declaration.name}",
        stage=stage,
        executor=executor,
    )
    log_ratio = np.sum(proposed_logs - factor_log_likelihood[:, factor_indices], axis=1)
    accepted = np.empty(chains, dtype=bool)
    for chain, rng in enumerate(rngs):
        accepted[chain] = np.log(rng.random()) < min(0.0, log_ratio[chain])

    for flat_slice, candidate in zip(layout.flat_slices, candidates, strict=True):
        effects[:, flat_slice] = np.where(
            accepted[:, None],
            candidate,
            effects[:, flat_slice],
        )
    if factor_indices.size:
        predictors[:, factor_indices] = np.where(
            accepted[:, None, None],
            proposed_predictors,
            predictors[:, factor_indices],
        )
        factor_log_likelihood[:, factor_indices] = np.where(
            accepted[:, None],
            proposed_logs,
            factor_log_likelihood[:, factor_indices],
        )
    squared_jump = np.where(accepted, squared_jump / layout.dimension, 0.0)
    return CommunityStats(
        layout.declaration.name,
        accepted,
        squared_jump,
        layout.dimension,
        int(factor_indices.size),
        scorer.cost - before,
    )


def _community_pcn(
    compiled: CompiledFactorGraph,
    scorer: FactorGraphScorer,
    state: GraphState,
    rngs: tuple[np.random.Generator, ...],
    layout: _CommunityLayout,
    scale: float,
    stage: str,
    executor: Executor | None,
) -> tuple[GraphState, CommunityStats]:
    effects = state.effect_values.copy()
    predictors = state.predictors.copy()
    factor_log_likelihood = state.factor_log_likelihood.copy()
    stats = _community_pcn_inplace(
        compiled,
        scorer,
        effects,
        predictors,
        factor_log_likelihood,
        state.covariance_parameters,
        rngs,
        layout,
        scale,
        stage,
        executor,
        {},
    )
    return GraphState._from_owned(
        state.fixed_values,
        effects,
        state.covariance_parameters,
        predictors,
        factor_log_likelihood,
    ), stats


def community_pcn(
    compiled: CompiledFactorGraph,
    scorer: FactorGraphScorer,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    community: GraphCommunity,
    scale: float,
    *,
    stage: str = "production",
    executor: Executor | None = None,
) -> tuple[GraphState, CommunityStats]:
    """Jointly update one community with one MH decision per chain."""

    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a nonempty string")
    return _community_pcn(
        compiled,
        scorer,
        state,
        generators,
        _layout(compiled, community),
        _pcn_scale(scale, "community scale"),
        stage,
        executor,
    )


def _community_scales(
    communities: tuple[GraphCommunity, ...],
    values: float | Sequence[float] | Mapping[str, float],
) -> tuple[float, ...]:
    if isinstance(values, Mapping):
        expected = {community.name for community in communities}
        if set(values) != expected:
            raise ValueError("scales keys must match the graph community names")
        return tuple(
            _pcn_scale(values[community.name], f"scale for {community.name}")
            for community in communities
        )
    if isinstance(values, Real) and not isinstance(values, (bool, np.bool_)):
        scale = _pcn_scale(values, "community scale")
        return (scale,) * len(communities)
    sequence = tuple(values)
    if len(sequence) != len(communities):
        raise ValueError("scales must have one entry per graph community")
    return tuple(
        _pcn_scale(value, f"scale for {community.name}")
        for community, value in zip(communities, sequence, strict=True)
    )


def prepared_community_sweep(
    plan: CommunityPlan,
    scorer: FactorGraphScorer,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    *,
    scales: float | Sequence[float] | Mapping[str, float],
    stage: str = "production",
    executor: Executor | None = None,
) -> tuple[GraphState, CommunitySweepStats]:
    """Run a previously prepared partition using one mutable sweep workspace."""

    if not isinstance(plan, CommunityPlan):
        raise TypeError("plan must be a CommunityPlan")
    compiled = plan._compiled
    if scorer.compiled is not compiled:
        raise ValueError("community plan and scorer use different compiled graphs")
    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a nonempty string")
    resolved_scales = _community_scales(plan.communities, scales)
    before = scorer.cost
    if not plan._layouts:
        return state, CommunitySweepStats((), scorer.cost - before)

    effects = state.effect_values.copy()
    predictors = state.predictors.copy()
    factor_log_likelihood = state.factor_log_likelihood.copy()
    choleskies: dict[tuple[int, int], Array] = {}
    stats: list[CommunityStats] = []
    for layout, scale in zip(plan._layouts, resolved_scales, strict=True):
        stats.append(
            _community_pcn_inplace(
                compiled,
                scorer,
                effects,
                predictors,
                factor_log_likelihood,
                state.covariance_parameters,
                generators,
                layout,
                scale,
                stage,
                executor,
                choleskies,
            )
        )
    output = GraphState._from_owned(
        state.fixed_values,
        effects,
        state.covariance_parameters,
        predictors,
        factor_log_likelihood,
    )
    return output, CommunitySweepStats(tuple(stats), scorer.cost - before)


def community_sweep(
    compiled: CompiledFactorGraph,
    scorer: FactorGraphScorer,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
    communities: Sequence[GraphCommunity],
    *,
    scales: float | Sequence[float] | Mapping[str, float],
    stage: str = "production",
    executor: Executor | None = None,
) -> tuple[GraphState, CommunitySweepStats]:
    """Sequentially compose exact joint updates for a complete partition."""

    return prepared_community_sweep(
        prepare_communities(compiled, communities),
        scorer,
        state,
        rngs,
        scales=scales,
        stage=stage,
        executor=executor,
    )


__all__ = [
    "CommunityPlan",
    "CommunityStats",
    "CommunitySweepStats",
    "GraphCommunity",
    "build_random_effect_communities",
    "community_pcn",
    "community_sweep",
    "prepare_communities",
    "prepared_community_sweep",
    "validate_communities",
]
