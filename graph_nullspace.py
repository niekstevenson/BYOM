"""Joint Gaussian draws along compiler-certified predictor-null directions.

This module combines existing centered and invariant-shift identities. It does
not classify small singular values of the observation design as exact zeros.
Given a fixed full-rank direction matrix N, x + N a has the same likelihood;
the exact conditional for a has precision N.T P N and natural parameter
-N.T P (x - m), with the live full Gaussian prior precision P.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import qr

from .factor_graph import CompiledFactorGraph, GraphLikelihoodCost
from .graph_kernel import (
    GraphState,
    _unpack_covariance,
    _validate_rngs,
    _validate_state,
)
from .graph_structure import _normal_from_precision, _precision, _predictor_error
from .model import Array, frozen


@dataclass(frozen=True, slots=True)
class NullspacePlan:
    compiled: CompiledFactorGraph
    basis: Array
    fixed_precision: Array
    fixed_weights: tuple[Array, ...]
    term_directions: tuple[Array, ...]

    @property
    def dimension(self) -> int:
        return self.basis.shape[1]


@dataclass(frozen=True, slots=True)
class NullspaceStats:
    squared_jump: Array
    maximum_predictor_error: float
    cost: GraphLikelihoodCost = field(default_factory=GraphLikelihoodCost.zero)

    def __post_init__(self) -> None:
        jump = np.asarray(self.squared_jump, dtype=float)
        if jump.ndim != 1 or np.any(jump < 0.0) or not np.all(np.isfinite(jump)):
            raise ValueError("nullspace movement must be a finite nonnegative vector")
        if (
            not np.isfinite(self.maximum_predictor_error)
            or self.maximum_predictor_error < 0
        ):
            raise ValueError("nullspace predictor error must be finite and nonnegative")
        if self.cost != GraphLikelihoodCost.zero():
            raise ValueError("nullspace draws must use zero likelihood rows")
        object.__setattr__(self, "squared_jump", frozen(jump))


def prepare_nullspace(compiled: CompiledFactorGraph) -> NullspacePlan:
    """Combine declared exact identities and discard redundant directions.

    QR is used only to find a basis of the span of previously certified
    identities. Its rank tolerance may omit a nearly redundant direction; this
    narrows the updated fiber rather than introducing an approximate one.
    No direction outside those identities is inferred from graph geometry.
    """

    fixed_dimension = compiled.fixed_dimension
    dimension = fixed_dimension + compiled.effect_dimension
    directions: list[Array] = []
    for item in compiled.centered_associations:
        block = compiled.fixed_blocks[item.fixed_index]
        term = compiled.terms[item.term_index]
        columns = np.zeros((dimension, block.dimension))
        columns[block.coefficient_slice] = np.eye(block.dimension)
        term_slice = slice(
            fixed_dimension + term.effect_slice.start,
            fixed_dimension + term.effect_slice.stop,
        )
        mapping = item.declaration.coefficient_map
        columns[term_slice] = -np.broadcast_to(
            mapping, (term.levels, term.dimension, block.dimension)
        ).reshape(term.levels * term.dimension, block.dimension)
        directions.extend(columns.T)
    for item in compiled.invariant_shifts:
        column = np.zeros(dimension)
        for term_index, direction in (
            (item.positive_index, item.declaration.positive_direction),
            (item.negative_index, -item.declaration.negative_direction),
        ):
            term = compiled.terms[term_index]
            term_slice = slice(
                fixed_dimension + term.effect_slice.start,
                fixed_dimension + term.effect_slice.stop,
            )
            column[term_slice] = np.tile(direction, term.levels)
        directions.append(column)

    if directions:
        raw = np.column_stack(directions)
        # Normalize declared directions before rank selection so their arbitrary
        # coefficient units do not select which identities survive.
        raw /= np.linalg.norm(raw, axis=0)
        orthogonal, triangular, _ = qr(raw, mode="economic", pivoting=True)
        diagonal = np.abs(np.diag(triangular))
        tolerance = 256.0 * np.finfo(float).eps * max(raw.shape) * diagonal[0]
        rank = int(np.count_nonzero(diagonal > tolerance))
        basis = orthogonal[:, :rank]
        # These fixed blocks skip their ordinary paid update. Rank reduction
        # must therefore retain their complete joint fixed-coordinate support,
        # even when the effect parts make declared columns nearly parallel.
        covered = np.zeros(fixed_dimension, dtype=bool)
        for item in compiled.centered_associations:
            covered[compiled.fixed_blocks[item.fixed_index].coefficient_slice] = True
        projected = basis[:fixed_dimension][covered]
        if projected.shape[0]:
            row_scale = np.linalg.norm(projected, axis=1)
            normalized = projected / np.where(row_scale > 0, row_scale, 1)[:, None]
            singular = np.linalg.svd(normalized, compute_uv=False)
            threshold = (
                256.0 * np.finfo(float).eps * max(normalized.shape) * singular[0]
                if singular.size
                else 0.0
            )
            if np.count_nonzero(singular > threshold) < projected.shape[0]:
                raise ValueError(
                    "joint nullspace numerical rank loses fixed-effect directions; "
                    "rescale the model coherently, or disable structural updates "
                    "with use_structural_routes=False and joint_nullspace=False"
                )
        _predictor_error(
            compiled,
            basis[:fixed_dimension].T,
            basis[fixed_dimension:].T,
            np.zeros((rank, compiled.factor_count, compiled.response_dimension)),
        )
    else:
        basis = np.zeros((dimension, 0))
    basis = frozen(basis)
    rank = basis.shape[1]
    fixed_precision = np.zeros((rank, rank))
    fixed_weights: list[Array] = []
    for block in compiled.fixed_blocks:
        block_basis = basis[block.coefficient_slice]
        weights = block_basis.T @ _precision(block.prior_cholesky)
        fixed_precision += weights @ block_basis
        fixed_weights.append(frozen(weights))
    term_directions = tuple(
        frozen(
            basis[
                fixed_dimension + term.effect_slice.start : fixed_dimension
                + term.effect_slice.stop
            ].reshape(term.levels, term.dimension, rank)
        )
        for term in compiled.terms
    )
    return NullspacePlan(
        compiled, basis, frozen(fixed_precision), tuple(fixed_weights), term_directions
    )


def nullspace_update(
    plan: NullspacePlan,
    state: GraphState,
    rngs: Sequence[np.random.Generator],
) -> tuple[GraphState, NullspaceStats]:
    """Redraw the complete certified Gaussian fiber without likelihood calls."""

    compiled = plan.compiled
    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    if plan.dimension == 0:
        return state, NullspaceStats(np.zeros(len(generators)), 0.0)

    current = np.concatenate((state.fixed_values, state.effect_values), axis=1)
    candidate = current.copy()
    for chain, rng in enumerate(generators):
        precision = plan.fixed_precision.copy()
        natural = np.zeros(plan.dimension)
        for block, weights in zip(
            compiled.fixed_blocks, plan.fixed_weights, strict=True
        ):
            natural += weights @ (
                block.prior_mean - state.fixed_values[chain, block.coefficient_slice]
            )
        for term, directions in zip(compiled.terms, plan.term_directions, strict=True):
            covariance = _unpack_covariance(
                state.covariance_parameters[chain, term.covariance_slice],
                term.dimension,
            )
            weighted = np.einsum("de,gei->gdi", _precision(covariance), directions)
            precision += np.einsum("gdi,gdj->ij", directions, weighted)
            effects = state.effect_values[chain, term.effect_slice].reshape(
                term.levels, term.dimension
            )
            natural -= np.einsum("gdi,gd->i", weighted, effects)
        displacement = _normal_from_precision(rng, precision, natural)
        candidate[chain] += plan.basis @ displacement

    fixed = candidate[:, : compiled.fixed_dimension].copy()
    effects = candidate[:, compiled.fixed_dimension :].copy()
    error = _predictor_error(compiled, fixed, effects, state.predictors)
    result = GraphState._from_owned(
        fixed,
        effects,
        state.covariance_parameters,
        state.predictors,
        state.factor_log_likelihood,
    )
    return result, NullspaceStats(np.sum(np.square(candidate - current), axis=1), error)
