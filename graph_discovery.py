"""Held-group GESS discovery for additive factor graphs.

The caller owns duration, checkpoints, final quadratic construction, and later
warm-up. Every true bracket goes through the supplied graph scorer once.
"""

from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from .gess import gess_update
from .graph_collapsed import _leave_one_out
from .graph_kernel import (
    GraphState,
    _pack_covariance,
    _sample_auxiliary,
    _sample_covariance_factor,
    _unpack_covariance,
    update_covariances,
)
from .graph_quadratic import MixtureGuide, QuadraticGuide
from .graph_structure import centered_association_update, invariant_shift_update
from .student import StudentTComponent, fit_robust_student_t_component

_FIELDS = (
    "fixed_values",
    "effect_values",
    "covariance_parameters",
    "predictors",
    "factor_log_likelihood",
)


def population_size(compiled, chains):
    associated = {item.fixed_index for item in compiled.centered_associations}
    dimensions = [term.dimension for term in compiled.terms]
    dimensions.extend(
        block.dimension
        for block in compiled.fixed_blocks
        if block.index not in associated
    )
    return 2 * max(32, max(dimensions, default=1) + 2, (chains + 1) // 2)


def subset_state(state, indices):
    return GraphState._from_owned(
        *(getattr(state, name)[indices].copy() for name in _FIELDS)
    )


def _replace_members(state, indices, updated):
    arrays = []
    for name in _FIELDS:
        value = getattr(state, name).copy()
        value[indices] = getattr(updated, name)
        arrays.append(value)
    return GraphState._from_owned(*arrays)


def _covariance(compiled, state, term):
    chol = _unpack_covariance(
        state.covariance_parameters[:, term.covariance_slice], term.dimension
    )
    return chol @ chol.swapaxes(-1, -2)


def centered_offset(compiled, state, term):
    """Sum certified H_g beta maps once each; no inverse predictor map."""
    offset = np.zeros((len(state.fixed_values), term.levels, term.dimension))
    seen = set()
    for association in compiled.centered_associations:
        if association.term_index != term.index:
            continue
        if association.fixed_index in seen:
            raise ValueError("duplicate fixed association for one random term")
        seen.add(association.fixed_index)
        block = compiled.fixed_blocks[association.fixed_index]
        beta = state.fixed_values[:, block.coefficient_slice]
        mapping = association.declaration.coefficient_map
        if mapping.ndim == 2:
            offset += np.einsum("dq,cq->cd", mapping, beta)[:, None, :]
        else:
            offset += np.einsum("gdq,cq->cgd", mapping, beta)
    return offset


def _fitting_blocks(compiled, state):
    associated = {item.fixed_index for item in compiled.centered_associations}
    for block in compiled.fixed_blocks:
        if block.index not in associated and len(block.affected_factors):
            yield (
                ("fixed", block.index),
                state.fixed_values[:, block.coefficient_slice],
                block.prior_cholesky @ block.prior_cholesky.T,
            )
    for term in compiled.terms:
        alpha = compiled.effect_view(state.effect_values, term.index) + centered_offset(
            compiled, state, term
        )
        covariance = _covariance(compiled, state, term).mean(axis=0)
        for level, factors in enumerate(term.level_factors):
            if len(factors):
                yield ("term", term.index, level), alpha[:, level], covariance


def fit_population_references(compiled, held_state):
    """Fit only held complete states, using the shared robust t5 recipe."""
    return {
        key: fit_robust_student_t_component(rows, reference_covariance=covariance)
        for key, rows, covariance in _fitting_blocks(compiled, held_state)
    }


def _precision(chol):
    """Use the stored factor directly; forming Sigma can erase a small pivot."""
    return np.stack(
        [
            cho_solve((item, True), np.eye(item.shape[0]), check_finite=False)
            for item in chol
        ]
    )


def _block(
    compiled,
    scorer,
    state,
    rngs,
    current,
    precision,
    prior_mean,
    design,
    factors,
    references,
    label,
    executor,
    collapsed=None,
):
    """Return actual accepted predictors/logs from the last pending callback."""
    factors = np.asarray(factors, dtype=np.int64)
    chains, dimension = current.shape
    if not len(factors):
        if collapsed is not None:
            factors_chol, degrees = collapsed
            output = np.stack(
                [
                    factors_chol[c]
                    @ rng.normal(size=dimension)
                    / np.sqrt(rng.chisquare(degrees))
                    for c, rng in enumerate(rngs)
                ]
            )
            return (
                output,
                state.predictors[:, factors].copy(),
                state.factor_log_likelihood[:, factors].copy(),
                np.zeros(chains, dtype=np.int64),
            )
        covariance = np.linalg.inv(precision)
        output = np.stack(
            [
                prior_mean
                + np.linalg.cholesky(covariance[c]) @ rng.normal(size=dimension)
                for c, rng in enumerate(rngs)
            ]
        )
        return (
            output,
            state.predictors[:, factors].copy(),
            state.factor_log_likelihood[:, factors].copy(),
            np.zeros(chains, dtype=np.int64),
        )
    candidate_eta = state.predictors[:, factors].copy()
    candidate_logs = state.factor_log_likelihood[:, factors].copy()

    def prior(rows, indices):
        if collapsed is not None:
            factors_chol, degrees = collapsed
            white = np.stack(
                [
                    solve_triangular(
                        factors_chol[i], row, lower=True, check_finite=False
                    )
                    for row, i in zip(rows, indices, strict=True)
                ]
            )
            return (
                -0.5 * (degrees + dimension) * np.log1p(np.sum(white * white, axis=1))
            )
        delta = rows - prior_mean
        return -0.5 * np.einsum("ci,cij,cj->c", delta, precision[indices], delta)

    def target(rows, indices):
        # Preserve the cached likelihood input exactly at an unchanged state.
        eta = state.predictors[indices[:, None], factors] + np.einsum(
            "fpi,ci->cfp", design, rows - current[indices]
        )
        logs = scorer.score_factors(
            factors, eta, kernel=label, stage="population", executor=executor
        )
        candidate_eta[indices], candidate_logs[indices] = eta, logs
        return prior(rows, indices) + logs.sum(axis=1)

    cached = prior(current, np.arange(chains)) + candidate_logs.sum(axis=1)
    output, _, steps = gess_update(current, cached, rngs, references, target)
    # Each accepted chain left the pending set at its final callback. Re-scoring
    # output would duplicate a paid endpoint; subtraction would damage its cache.
    return output, candidate_eta, candidate_logs, steps


def _group(compiled, scorer, state, held, rngs, executor):
    started = perf_counter()
    references = fit_population_references(compiled, held)
    fit_seconds = perf_counter() - started
    associated = {item.fixed_index for item in compiled.centered_associations}
    brackets = {}
    for block in compiled.fixed_blocks:
        if block.index in associated:
            continue
        factors = np.asarray(block.affected_factors, dtype=np.int64)
        chol = block.prior_cholesky
        precision = _precision(np.broadcast_to(chol, (len(rngs),) + chol.shape))
        reference = references.get(("fixed", block.index))
        label = f"population:fixed:{block.name}"
        value, eta, logs, steps = _block(
            compiled,
            scorer,
            state,
            rngs,
            state.fixed_values[:, block.coefficient_slice],
            precision,
            block.prior_mean,
            block.design[factors],
            factors,
            None if reference is None else (reference,) * len(rngs),
            label,
            executor,
        )
        fixed, predictors, cache = (
            state.fixed_values.copy(),
            state.predictors.copy(),
            state.factor_log_likelihood.copy(),
        )
        fixed[:, block.coefficient_slice], predictors[:, factors], cache[:, factors] = (
            value,
            eta,
            logs,
        )
        state = GraphState._from_owned(
            fixed, state.effect_values, state.covariance_parameters, predictors, cache
        )
        brackets[label] = steps
    for term in compiled.terms:
        old_chol = _unpack_covariance(
            state.covariance_parameters[:, term.covariance_slice], term.dimension
        )
        auxiliary = [
            _sample_auxiliary(rng, chol, term.huang_wand_df, term.huang_wand_scale)
            for rng, chol in zip(rngs, old_chol, strict=True)
        ]
        precision = None
        offsets = centered_offset(compiled, state, term)
        for level, factor_indices in enumerate(term.level_factors):
            factors = np.asarray(factor_indices, dtype=np.int64)
            reference = references.get(("term", term.index, level))
            active_references = (
                None
                if reference is None
                else tuple(
                    StudentTComponent(
                        reference.mean - offset,
                        reference.scale,
                        reference.degrees_of_freedom,
                    )
                    for offset in offsets[:, level]
                )
            )
            label = f"population:term:{term.name}:{level}"
            effects = compiled.effect_view(state.effect_values, term.index)
            scatter = np.stack(
                [
                    _leave_one_out(effects[c], level, auxiliary[c], term.huang_wand_df)
                    for c in range(len(rngs))
                ]
            )
            marginal = (scatter, term.huang_wand_df + term.levels - 1.0)
            value, eta, logs, steps = _block(
                compiled,
                scorer,
                state,
                rngs,
                compiled.effect_view(state.effect_values, term.index)[:, level],
                precision,
                np.zeros(term.dimension),
                term.design[factors],
                factors,
                active_references,
                label,
                executor,
                collapsed=marginal,
            )
            effects, predictors, cache = (
                state.effect_values.copy(),
                state.predictors.copy(),
                state.factor_log_likelihood.copy(),
            )
            view = effects[:, term.effect_slice].reshape(
                len(rngs), term.levels, term.dimension
            )
            view[:, level], predictors[:, factors], cache[:, factors] = value, eta, logs
            state = GraphState._from_owned(
                state.fixed_values,
                effects,
                state.covariance_parameters,
                predictors,
                cache,
            )
            brackets[label] = steps
        covariance = state.covariance_parameters.copy()
        effects = compiled.effect_view(state.effect_values, term.index)
        for c, rng in enumerate(rngs):
            covariance[c, term.covariance_slice] = _pack_covariance(
                _sample_covariance_factor(
                    rng, effects[c], auxiliary[c], term.huang_wand_df
                )
            )
        state = GraphState._from_owned(
            state.fixed_values,
            state.effect_values,
            covariance,
            state.predictors,
            state.factor_log_likelihood,
        )
    for shift in compiled.invariant_shifts:
        state, _ = invariant_shift_update(compiled, state, rngs, shift)
    for _ in range(8):
        for association in compiled.centered_associations:
            state, _ = centered_association_update(compiled, state, rngs, association)
        if compiled.terms:
            state = update_covariances(compiled, state, rngs, scans=1)
    return state, brackets, len(references), fit_seconds


def population_sweep(compiled, scorer, state, rngs, executor=None):
    """One exact product-target sweep; caller owns construction stopping."""
    population = len(state.fixed_values)
    if population < 4 or population % 2 or len(rngs) != population:
        raise ValueError(
            "population needs an even number of at least four states and RNGs"
        )
    before = scorer.cost
    groups = np.split(np.arange(population), 2)
    brackets, fits, fit_seconds = {}, 0, 0.0
    for half, (active, held) in enumerate((groups, groups[::-1])):
        updated, steps, count, seconds = _group(
            compiled,
            scorer,
            subset_state(state, active),
            subset_state(state, held),
            tuple(rngs[int(index)] for index in active),
            executor,
        )
        state = _replace_members(state, active, updated)
        brackets.update({f"half{half}:{key}": value for key, value in steps.items()})
        fits, fit_seconds = fits + count, fit_seconds + seconds
    return state, {
        "cost": (scorer.cost - before).to_record(),
        "bracket_steps": brackets,
        "reference_fits": fits,
        "reference_fit_seconds": fit_seconds,
        "free_covariance_scans": 16 if compiled.terms else 0,
        "free_association_updates": 16 * len(compiled.centered_associations),
        "free_shift_updates": 2 * len(compiled.invariant_shifts),
    }


def reduce_population(compiled, state, rngs, guide, chains):
    """Select complete members closest to the deployed conditional references.

    Minimize the worst squared Mahalanobis distance per dimension within each
    fixed stratum. This is an initialization ranking, never a support test: all
    finite states may start the exactly corrected sampler. No RNG is drawn.
    """
    chart = guide.components[0] if isinstance(guide, MixtureGuide) else guide
    population = len(state.fixed_values)
    if (
        not isinstance(chart, QuadraticGuide)
        or len(rngs) != population
        or not 1 <= chains <= population
    ):
        raise ValueError(
            "reduction requires a Student quadratic guide and valid chain count"
        )
    maximum = np.zeros(population)

    def measure(current, precision, prior_mean, design, factors, key):
        if not len(factors):
            return
        for chain, value in enumerate(current):
            mean, chol = chart._conditional(
                value,
                precision[chain],
                prior_mean,
                design,
                factors,
                state.predictors[chain, factors],
                key,
            )
            with np.errstate(over="ignore", invalid="ignore"):
                white = chol.T @ (value - mean)
                radius = float(white @ white) / current.shape[1]
            maximum[chain] = (
                max(maximum[chain], radius) if np.isfinite(radius) else float("inf")
            )

    for block in compiled.fixed_blocks:
        chol = block.prior_cholesky
        factors = np.asarray(block.affected_factors, dtype=np.int64)
        measure(
            state.fixed_values[:, block.coefficient_slice],
            _precision(np.broadcast_to(chol, (population,) + chol.shape)),
            block.prior_mean,
            block.design[factors],
            factors,
            (compiled, "fixed", block.index),
        )
    for term in compiled.terms:
        precision = _precision(
            _unpack_covariance(
                state.covariance_parameters[:, term.covariance_slice], term.dimension
            )
        )
        for level, factor_indices in enumerate(term.level_factors):
            factors = np.asarray(factor_indices, dtype=np.int64)
            measure(
                compiled.effect_view(state.effect_values, term.index)[:, level],
                precision,
                np.zeros(term.dimension),
                term.design[factors],
                factors,
                (compiled, "term", term.index, level),
            )
    selected = []
    for stratum in np.array_split(np.arange(population), chains):
        selected.append(int(stratum[np.argmin(maximum[stratum])]))
    return (
        subset_state(state, selected),
        tuple(rngs[index] for index in selected),
        {
            "selected_indices": tuple(selected),
            "maximum_squared_distance_per_dimension": tuple(
                float(maximum[index]) for index in selected
            ),
        },
    )
