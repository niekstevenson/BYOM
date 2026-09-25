"""Named draws, movement summaries and likelihood accounting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .covariance import unpack_covariance
from .factor_graph import GraphLikelihoodCost
from .model import Array, HuangWandModel


@dataclass(frozen=True, slots=True)
class TermHierarchyDraws:
    """Packed draws with a lazily materialized covariance factor."""

    packed: Array
    dimension: int
    _cholesky_cache: Array | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def cholesky(self) -> Array:
        cached = self._cholesky_cache
        if cached is None:
            cached = unpack_covariance(self.packed, self.dimension)
            cached.setflags(write=False)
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
    structural_movement: Mapping[str, StructuralMovementSummary]
    fixed_scales: Mapping[str, float]
    term_scales: Mapping[str, Array]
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
    _unary_model: HuangWandModel | None = field(default=None, repr=False, compare=False)
    transport_diagnostics: Mapping[str, Mapping[str, float | int]] = field(
        default_factory=dict, kw_only=True
    )
    discovery_diagnostics: Mapping[str, Any] = field(default_factory=dict, kw_only=True)
    mechanism_diagnostics: Mapping[str, Any] = field(default_factory=dict, kw_only=True)

    @property
    def chains(self) -> int:
        return int(self.factor_log_likelihood.shape[0])

    @property
    def iterations(self) -> int:
        return int(self.factor_log_likelihood.shape[1])

    @property
    def log_likelihood(self) -> Array:
        """Factor log-likelihood draws."""

        return self.factor_log_likelihood

    @property
    def total_log_likelihood(self) -> Array:
        return np.sum(self.factor_log_likelihood, axis=-1)

    @property
    def global_draws(self) -> Array:
        """Unary ``[mean, covariance]`` packed draws."""

        if self._unary_model is None:
            raise AttributeError("global_draws is defined only for a HuangWandModel")
        return np.concatenate(
            (self.fixed_draws["population"], self.hierarchy_draws["site"].packed),
            axis=-1,
        )

    @property
    def local_draws(self) -> Array:
        """Unary local coordinates reconstructed as mean plus deviation."""

        if self._unary_model is None:
            raise AttributeError("local_draws is defined only for a HuangWandModel")
        return self.fixed_draws["population"][:, :, None, :] + self.effect_draws["site"]
