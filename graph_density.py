"""Exact target-density components for compiled graph states.

Covariance densities are with respect to the sampler's packed
``(log marginal scale, unconstrained partial correlation)`` coordinates.  This
is the same coordinate measure used by the shared unary Huang--Wand model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln, multigammaln

from .factor_graph import CompiledFactorGraph
from .graph_kernel import GraphState, _unpack_covariance

Array = np.ndarray


@dataclass(frozen=True, slots=True)
class GraphDensity:
    fixed_prior: Array
    effect_prior: Array
    covariance_prior: Array
    likelihood: Array

    @property
    def total(self) -> Array:
        return (
            self.fixed_prior
            + self.effect_prior
            + self.covariance_prior
            + self.likelihood
        )


def _fixed_log_density(values: Array, mean: Array, cholesky: Array) -> Array:
    standardized = solve_triangular(
        cholesky,
        (values - mean).T,
        lower=True,
        check_finite=False,
    ).T
    dimension = mean.size
    constant = -0.5 * dimension * np.log(2.0 * np.pi) - np.log(np.diag(cholesky)).sum()
    return constant - 0.5 * np.einsum("ij,ij->i", standardized, standardized)


def _effect_log_density(values: Array, cholesky: Array) -> float:
    standardized = solve_triangular(
        cholesky,
        values.T,
        lower=True,
        check_finite=False,
    ).T
    levels, dimension = values.shape
    return float(
        -0.5 * levels * dimension * np.log(2.0 * np.pi)
        - levels * np.log(np.diag(cholesky)).sum()
        - 0.5 * np.einsum("ij,ij->", standardized, standardized)
    )


def _huang_wand_log_density(
    packed: Array,
    dimension: int,
    degrees: float,
    prior_scale: Array,
) -> float:
    """Marginal Huang--Wand density in packed covariance coordinates."""

    cholesky = _unpack_covariance(packed, dimension)
    scale = np.exp(packed[:dimension])
    correlation_cholesky = cholesky / scale[:, None]
    inverse = solve_triangular(
        correlation_cholesky,
        np.eye(dimension),
        lower=True,
        check_finite=False,
    )
    inverse_diagonal = np.einsum("ij,ij->j", inverse, inverse)
    eta = packed[dimension:]
    log_one_minus = 2.0 * (np.log(2.0) - np.logaddexp(eta, -eta))
    partial_columns = (
        np.concatenate([np.arange(row) for row in range(1, dimension)])
        if dimension > 1
        else np.empty(0)
    )
    log_determinant = 2.0 * np.log(scale).sum() + log_one_minus.sum()
    correlation_jacobian = 0.5 * np.sum((dimension - partial_columns) * log_one_minus)
    integrated_shape = 0.5 * (degrees + dimension)
    log_rate = np.logaddexp(
        np.log(degrees) + np.log(inverse_diagonal) - 2.0 * np.log(scale),
        -2.0 * np.log(prior_scale),
    )
    covariance_degrees = degrees + dimension - 1.0
    constant = float(
        0.5 * dimension * covariance_degrees * np.log(degrees)
        - multigammaln(0.5 * covariance_degrees, dimension)
        + np.sum(-np.log(prior_scale) - gammaln(0.5) + gammaln(integrated_shape))
        + dimension * np.log(2.0)
    )
    return float(
        constant
        - 0.5 * (degrees + 2.0 * dimension) * log_determinant
        - integrated_shape * log_rate.sum()
        + (dimension + 1.0) * np.log(scale).sum()
        + correlation_jacobian
    )


def graph_density(
    compiled: CompiledFactorGraph,
    state: GraphState,
) -> GraphDensity:
    """Evaluate all exact target components for each chain."""

    chains = state.fixed_values.shape[0]
    if state.fixed_values.shape[1] != compiled.fixed_dimension:
        raise ValueError("state does not match compiled fixed dimension")
    if state.effect_values.shape[1] != compiled.effect_dimension:
        raise ValueError("state does not match compiled effect dimension")
    if state.covariance_parameters.shape[1] != compiled.covariance_dimension:
        raise ValueError("state does not match compiled covariance dimension")
    if state.predictors.shape != (
        chains,
        compiled.factor_count,
        compiled.response_dimension,
    ):
        raise ValueError("state does not match compiled predictor dimensions")
    if state.factor_log_likelihood.shape != (chains, compiled.factor_count):
        raise ValueError("state does not match compiled factor dimension")

    fixed = np.zeros(chains)
    effects = np.zeros(chains)
    covariance = np.zeros(chains)
    for block in compiled.fixed_blocks:
        fixed += _fixed_log_density(
            state.fixed_values[:, block.coefficient_slice],
            block.prior_mean,
            block.prior_cholesky,
        )
    for term in compiled.terms:
        values = compiled.effect_view(state.effect_values, term)
        for chain in range(chains):
            packed = state.covariance_parameters[chain, term.covariance_slice]
            cholesky = _unpack_covariance(packed, term.dimension)
            effects[chain] += _effect_log_density(values[chain], cholesky)
            covariance[chain] += _huang_wand_log_density(
                packed,
                term.dimension,
                term.huang_wand_df,
                term.huang_wand_scale,
            )
    likelihood = np.sum(state.factor_log_likelihood, axis=1)
    return GraphDensity(fixed, effects, covariance, likelihood)


__all__ = ["GraphDensity", "graph_density"]
