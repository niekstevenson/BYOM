"""Exact covariance/effect transport driven by a cheap Gaussian marginal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from .factor_graph import GraphLikelihoodCost
from .graph_kernel import (
    GraphState,
    _score_panel,
    _unpack_covariance,
    _validate_rngs,
    _validate_state,
)
from .graph_transport import (
    _conditioned_effects,
    _gaussian_conditional,
    _level_geometry,
)
from .model import frozen


@dataclass(frozen=True, slots=True)
class HamiltonianTransportStats:
    """Accepted squared-change sums and corrections for every scored endpoint.

    Invalid/unscored corrections are NaN; supported energy defects remain
    finite when a true-likelihood support rejection makes the residual -inf.
    """

    name: str
    accepted: np.ndarray
    squared_log_scale_jump: np.ndarray
    squared_partial_correlation_jump: np.ndarray
    invalid: np.ndarray
    gradient_evaluations: int
    cost: GraphLikelihoodCost
    energy_defect: np.ndarray
    residual_change: np.ndarray

    def __post_init__(self):
        for name in ("accepted", "invalid"):
            value = np.array(getattr(self, name), dtype=bool, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        for name in (
            "squared_log_scale_jump",
            "squared_partial_correlation_jump",
            "energy_defect",
            "residual_change",
        ):
            object.__setattr__(self, name, frozen(getattr(self, name)))


def _collapsed_value_gradient(packed, natural, curvature, prior_scale, degrees):
    """Marginal HW prior times exact quadratic integrals in [log tau, eta].

    The true likelihood is absent. All levels' K=I+L'HL solves are batched.
    The Jacobian is from independent covariance entries to packed coordinates.
    """
    dimension = natural.shape[1]
    if not np.all(np.isfinite(packed)):
        raise FloatingPointError("Hamiltonian covariance position is non-finite")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        factor = _unpack_covariance(packed, dimension)
        inverse = solve_triangular(
            factor, np.eye(dimension), lower=True, check_finite=False
        )
        log_rate = np.logaddexp(
            np.log(degrees) + 2.0 * np.log(np.hypot.reduce(inverse, axis=0)),
            -2.0 * np.log(prior_scale),
        )
        scaled_inverse = (
            inverse
            * np.exp(0.5 * (np.log(degrees + dimension) + np.log(degrees) - log_rate))[
                None, :
            ]
        )
        value = -(degrees + 2.0 * dimension) * np.log(np.diag(factor)).sum()
        value -= 0.5 * (degrees + dimension) * log_rate.sum()
        derivative = inverse.T @ (
            scaled_inverse @ scaled_inverse.T
            - (degrees + 2.0 * dimension) * np.eye(dimension)
        )

        weighted = curvature @ factor
        marginal = np.eye(dimension) + factor.T @ weighted
        chol = np.linalg.cholesky(marginal)
        inverse_marginal = np.linalg.solve(
            chol.swapaxes(-1, -2),
            np.linalg.solve(chol, np.broadcast_to(np.eye(dimension), chol.shape)),
        )
        linear = natural @ factor
        mean = (inverse_marginal @ linear[..., None])[..., 0]
        value += -np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum()
        value += 0.5 * np.sum(linear * mean)
        derivative += np.sum(
            natural[:, :, None] * mean[:, None, :]
            - weighted @ (inverse_marginal + mean[:, :, None] * mean[:, None, :]),
            axis=0,
        )

        rows, columns = np.tril_indices(dimension, -1)
        eta = packed[dimension:]
        partial = np.tanh(eta)
        log_sech = np.log(2.0) - np.logaddexp(eta, -eta)
        value += dimension * np.log(2.0) + (dimension + 1.0) * packed[:dimension].sum()
        value += np.sum((dimension - columns) * log_sech)
        gradient = np.empty_like(packed)
        product = derivative * factor
        gradient[:dimension] = product.sum(axis=1) + dimension + 1.0
        log_prefix = np.zeros_like(factor)
        log_prefix[rows, columns] = log_sech
        log_prefix = np.cumsum(log_prefix, axis=1) - log_prefix
        downstream = np.cumsum(product[:, ::-1], axis=1)[:, ::-1] - product
        gradient[dimension:] = (
            derivative[rows, columns]
            * np.exp(packed[rows] + log_prefix[rows, columns] + 2.0 * log_sech)
            - partial * downstream[rows, columns]
            - (dimension - columns) * partial
        )
    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("Hamiltonian Gaussian marginal is non-finite")
    return float(value), gradient


def _term_reference_natural(compiled, state, term, guide):
    """Chart-zero linear terms with every other graph contribution held live."""
    chart = guide.components[0] if hasattr(guide, "components") else guide
    current = compiled.effect_view(state.effect_values, term)
    natural = np.empty_like(current)
    with np.errstate(over="ignore", invalid="ignore"):
        for level, factors in enumerate(term.level_factors):
            design = term.design[factors]
            weighted, _ = chart._geometry(
                (compiled, "term", term.index, level), design, factors
            )
            complement = (
                state.predictors[:, factors]
                - np.einsum("fpi,ci->cfp", design, current[:, level])
                - chart.anchors[factors]
            )
            natural[:, level] = np.einsum("fpi,fp->i", design, chart.gradients[factors])
            natural[:, level] -= np.einsum("fip,cfp->ci", weighted, complement)
    return natural


def _leapfrog(position, momentum, step_size, evaluate):
    """Three fixed identity-mass steps followed by the reversal momentum flip."""
    candidate, velocity = position.copy(), momentum.copy()
    old_value, gradient = evaluate(candidate)
    with np.errstate(over="raise", invalid="raise"):
        velocity += 0.5 * step_size * gradient
        for step in range(3):
            candidate += step_size * velocity
            value, gradient = evaluate(candidate)
            if step < 2:
                velocity += step_size * gradient
        velocity += 0.5 * step_size * gradient
    if not np.all(np.isfinite(velocity)):
        raise FloatingPointError("Hamiltonian momentum is non-finite")
    return candidate, -velocity, old_value, value


def surrogate_hamiltonian_update(
    compiled,
    scorer,
    state,
    rngs,
    term,
    *,
    guide,
    step_size,
    stage="production",
    executor=None,
):
    """Joint covariance/effect endpoint with one true incident-factor correction.

    Hold the live complementary chart-zero natural parameters, canonical PSD
    curvature and precision-Cholesky residual z fixed through three leapfrog
    steps. Integrate the HW auxiliaries analytically. The final MH ratio is
    delta collapsed log density - delta kinetic energy + delta true likelihood
    - delta quadratic, using exactly the same curvature/natural terms throughout.
    There is no inner acceptance or additional prior/Jacobian term.
    Invalid trajectories reject atomically and submit no likelihood rows.
    """
    _validate_state(compiled, state)
    generators = _validate_rngs(rngs, state.fixed_values.shape[0])
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a nonempty string")
    if np.ndim(step_size) != 0 or not np.isfinite(step_size) or step_size <= 0.0:
        raise ValueError("Hamiltonian step size must be a positive finite scalar")
    if guide.precisions.shape != (
        compiled.factor_count,
        compiled.response_dimension,
        compiled.response_dimension,
    ):
        raise ValueError("quadratic guide does not match the compiled graph")
    item = compiled._term(term)
    curvature, _ = _level_geometry(compiled, item, guide)
    before = scorer.cost
    current = compiled.effect_view(state.effect_values, item)
    candidate = current.copy()
    covariance = state.covariance_parameters.copy()
    invalid = np.zeros(len(generators), dtype=bool)
    correction = np.full(len(generators), np.nan)
    quadratic_change = np.zeros(len(generators))
    all_natural = _term_reference_natural(compiled, state, item, guide)
    gradient_evaluations = 0
    for chain, rng in enumerate(generators):
        packed = state.covariance_parameters[chain, item.covariance_slice]
        try:
            old_factor = _unpack_covariance(packed, item.dimension)
            natural = all_natural[chain]
            momentum = rng.normal(size=packed.size)

            def evaluate(position, natural=natural):
                nonlocal gradient_evaluations
                gradient_evaluations += 1
                return _collapsed_value_gradient(
                    position,
                    natural,
                    curvature,
                    item.huang_wand_scale,
                    item.huang_wand_df,
                )

            proposed, final_momentum, old_value, value = _leapfrog(
                packed, momentum, step_size, evaluate
            )
            new_factor = _unpack_covariance(proposed, item.dimension)
            old = _gaussian_conditional(natural, curvature, old_factor)
            new = _gaussian_conditional(natural, curvature, new_factor)
            transported = _conditioned_effects(current[chain], old, new)
            with np.errstate(over="raise", invalid="raise"):
                energy = (
                    value
                    - old_value
                    - 0.5 * (final_momentum @ final_momentum - momentum @ momentum)
                )
                difference = transported - current[chain]
                quadratic = np.sum(
                    difference
                    * (
                        natural
                        - 0.5
                        * (curvature @ (transported + current[chain])[..., None])[
                            ..., 0
                        ]
                    )
                )
            if (
                not np.all(np.isfinite(transported))
                or not np.isfinite(energy)
                or not np.isfinite(quadratic)
            ):
                raise FloatingPointError("Hamiltonian endpoint is non-finite")
            candidate[chain] = transported
            covariance[chain, item.covariance_slice] = proposed
            correction[chain] = energy
            quadratic_change[chain] = quadratic
        except (FloatingPointError, np.linalg.LinAlgError):
            invalid[chain] = True

    with np.errstate(over="ignore", invalid="ignore"):
        factors, delta = compiled.term_delta(item, candidate - current)
        predictors = state.predictors[:, factors] + delta
    # Predictor arithmetic can overflow even when coefficient endpoints are finite.
    invalid |= ~np.all(np.isfinite(predictors), axis=(1, 2))
    logs = state.factor_log_likelihood[:, factors].copy()
    valid = np.flatnonzero(~invalid)
    if valid.size:
        logs[valid] = _score_panel(
            scorer,
            factors,
            predictors[valid],
            kernel=f"surrogate_hamiltonian:{item.name}",
            stage=stage,
            executor=executor,
        )
        observer = getattr(scorer, "proposal_observer", None)
        if observer is not None:
            observer(
                factors, state.predictors[valid][:, factors], predictors[valid],
                state.factor_log_likelihood[valid][:, factors], logs[valid],
            )
    residual = (
        np.sum(logs - state.factor_log_likelihood[:, factors], axis=1)
        - quadratic_change
    )
    correction[invalid], residual[invalid] = np.nan, np.nan
    ratio = correction + residual
    accepted = np.zeros(len(generators), dtype=bool)
    for chain in valid:
        accepted[chain] = np.log(generators[chain].random()) < min(0.0, ratio[chain])
    jump = (
        covariance[:, item.covariance_slice]
        - state.covariance_parameters[:, item.covariance_slice]
    )
    squared_scales = np.sum(jump[:, : item.dimension] ** 2, axis=1)
    squared_partials = np.zeros(len(generators))
    if item.dimension > 1:
        old_partial = np.tanh(
            state.covariance_parameters[:, item.covariance_slice][:, item.dimension :]
        )
        new_partial = np.tanh(covariance[:, item.covariance_slice][:, item.dimension :])
        squared_partials = np.sum((new_partial - old_partial) ** 2, axis=1)
    effects = state.effect_values.copy()
    effects[:, item.effect_slice] = np.where(
        accepted[:, None, None], candidate, current
    ).reshape(len(generators), -1)
    covariance = np.where(accepted[:, None], covariance, state.covariance_parameters)
    all_predictors, all_logs = (
        state.predictors.copy(),
        state.factor_log_likelihood.copy(),
    )
    all_predictors[:, factors] = np.where(
        accepted[:, None, None], predictors, state.predictors[:, factors]
    )
    all_logs[:, factors] = np.where(
        accepted[:, None], logs, state.factor_log_likelihood[:, factors]
    )
    output = GraphState._from_owned(
        state.fixed_values, effects, covariance, all_predictors, all_logs
    )
    return output, HamiltonianTransportStats(
        item.name,
        accepted,
        np.where(accepted, squared_scales, 0.0),
        np.where(accepted, squared_partials, 0.0),
        invalid,
        gradient_evaluations,
        scorer.cost - before,
        correction,
        residual,
    )
