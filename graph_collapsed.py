"""Exact covariance-marginal Student MH and slice for Huang--Wand random terms.

Draw auxiliaries given the old covariance, update levels with covariance
integrated out, then restore covariance given the updated effects and auxiliaries.
No update may condition on the discarded covariance between these operations.
"""

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from .graph_kernel import (
    GraphState,
    RandomTermStats,
    _one_term_scale,
    _pack_covariance,
    _sample_auxiliary,
    _sample_covariance_factor,
    _score_changed_panel,
    _unpack_covariance,
)
from .graph_quadratic import MixtureGuide


def _leave_one_out(effects, level, auxiliary, degrees):
    """Factor the actual HW scatter without subtracting rounded Gram matrices."""
    values = np.asarray(effects)
    rows = np.vstack(
        (
            np.diag(np.sqrt(2.0 * degrees / auxiliary)),
            values[:level],
            values[level + 1 :],
        )
    )
    magnitude = float(np.max(np.abs(rows)))
    if not np.isfinite(magnitude) or magnitude <= 0.0:
        raise FloatingPointError("collapsed HW scale is invalid")
    upper = np.linalg.qr(rows / magnitude, mode="r")
    diagonal = np.diag(upper)
    if not np.all(np.isfinite(upper)) or np.any(diagonal == 0.0):
        raise FloatingPointError("collapsed HW scatter is numerically singular")
    upper *= np.where(diagonal < 0.0, -1.0, 1.0)[:, None]
    return upper.T * magnitude


def _collapsed_prior(cholesky, degrees):
    """Unnormalized predictive-t log density; degrees is its actual HW df."""
    dimension = cholesky.shape[0]

    def log_density(value):
        whitened = solve_triangular(cholesky, value, lower=True, check_finite=False)
        radius = float(whitened @ whitened)
        return -0.5 * (degrees + dimension) * np.log1p(radius)

    return log_density


def _subspace_slice(
    scorer, rngs, current, conditionals, priors, dimension, indices, design,
    predictors, logs, *, kernel, stage, executor,
):
    """Slice pi/q in a Gaussian-augmented Student reference subspace.

    The augmentation is pi(x) q(lambda|x) = pi(x)/q(x) times the
    Gaussian/gamma reference. Its geometry and unselected whitened coordinates
    stay fixed throughout each chain's bracket. Return the actual paid caches.
    """
    chains, full_dimension = current.shape
    centered, directions = np.zeros_like(current), np.zeros_like(current)
    angles, lower, upper, threshold = (np.empty(chains) for _ in range(4))

    def reference(value, chain):
        mean, chol = conditionals[chain]
        white = chol.T @ (value - mean)
        radius = float(white @ white)
        if not np.isfinite(radius):
            raise FloatingPointError("Student slice reference radius is non-finite")
        return -0.5 * (5.0 + full_dimension) * np.log1p(radius / 5.0)

    for chain, rng in enumerate(rngs):
        mean, chol = conditionals[chain]
        white = chol.T @ (current[chain] - mean)
        radius = float(white @ white)
        if not np.isfinite(radius):
            raise FloatingPointError("Student slice reference radius is non-finite")
        precision = rng.gamma(
            0.5 * (5.0 + full_dimension), scale=2.0 / (5.0 + radius)
        )
        if not np.isfinite(precision) or precision <= 0.0:
            raise FloatingPointError("Student slice gamma draw is invalid")
        selected = rng.choice(full_dimension, size=dimension, replace=False)
        centered[chain, selected] = white[selected]
        directions[chain, selected] = rng.normal(size=dimension) / np.sqrt(precision)
        threshold[chain] = (
            logs[chain].sum() + priors[chain](current[chain])
            - reference(current[chain], chain) - rng.exponential()
        )
        angles[chain] = rng.uniform(0.0, 2.0 * np.pi)
        lower[chain], upper[chain] = angles[chain] - 2.0 * np.pi, angles[chain]

    updated, accepted_predictors, accepted_logs = (
        current.copy(), predictors.copy(), logs.copy()
    )
    pending = np.arange(chains)
    while pending.size:
        white_delta = (
            -2.0 * centered[pending]
            * np.square(np.sin(0.5 * angles[pending]))[:, None]
            + directions[pending] * np.sin(angles[pending])[:, None]
        )
        delta = np.stack([
            solve_triangular(
                conditionals[chain][1].T, row, lower=False, check_finite=False
            )
            for chain, row in zip(pending, white_delta, strict=True)
        ])
        candidate = current[pending] + delta
        proposed = predictors[pending] + np.einsum("fpi,ci->cfp", design, delta)
        proposed_logs, _ = _score_changed_panel(
            scorer, indices, proposed, predictors[pending], logs[pending],
            kernel=kernel, stage=stage, executor=executor,
        )
        accepted = np.zeros(len(pending), dtype=bool)
        for row, chain in enumerate(pending):
            residual = (
                proposed_logs[row].sum() + priors[chain](candidate[row])
                - reference(candidate[row], chain)
            )
            if np.isnan(residual):
                raise FloatingPointError("Student slice residual is NaN")
            accepted[row] = residual > threshold[chain]
            if accepted[row]:
                updated[chain] = candidate[row]
                accepted_predictors[chain] = proposed[row]
                accepted_logs[chain] = proposed_logs[row]
            else:
                if angles[chain] < 0.0:
                    lower[chain] = angles[chain]
                else:
                    upper[chain] = angles[chain]
                if lower[chain] >= upper[chain]:
                    raise FloatingPointError("Student slice bracket collapsed")
                angles[chain] = rngs[chain].uniform(lower[chain], upper[chain])
        pending = pending[~accepted]
    return updated, accepted_predictors, accepted_logs


def collapsed_random_term(
    compiled,
    scorer,
    state,
    rngs,
    term,
    scale,
    *,
    stage="production",
    executor=None,
    guide,
    slice_dimensions=None,
    observe_level=None,
):
    """Collapsed level MH or subspace slice, then restore the HW covariance.

    ``slice_dimensions`` fixes one dimension per level for this sweep: zero
    selects the original MH kernel. The optional observer receives the term,
    level, selected dimension, old/new effect arrays and actual factor rows.
    """
    item = compiled.terms[term]
    if slice_dimensions is not None:
        slice_dimensions = np.array(slice_dimensions, copy=True)
        if (
            slice_dimensions.shape != (item.levels,)
            or not np.issubdtype(slice_dimensions.dtype, np.integer)
            or np.any(slice_dimensions < 0)
            or np.any(slice_dimensions > item.dimension)
        ):
            raise ValueError("slice dimensions must be integers from zero to the term dimension, one per level")
    scales = _one_term_scale(item, scale)
    before = scorer.cost
    effects = state.effect_values.copy()
    values = effects[:, item.effect_slice].reshape(
        len(rngs), len(item.level_names), item.dimension
    )
    predictors = state.predictors.copy()
    logs = state.factor_log_likelihood.copy()
    covariance = state.covariance_parameters.copy()
    degrees = item.huang_wand_df + len(item.level_names) - 1.0
    auxiliary, old_choleskies = [], []
    for chain, rng in enumerate(rngs):
        cholesky = _unpack_covariance(
            covariance[chain, item.covariance_slice], item.dimension
        )
        old_choleskies.append(cholesky)
        auxiliary.append(
            _sample_auxiliary(rng, cholesky, item.huang_wand_df, item.huang_wand_scale)
        )
    accepted = np.empty(values.shape[:2], dtype=bool)
    squared_jump = np.zeros(values.shape[:2])
    for level, factor_indices in enumerate(item.level_factors):
        slice_dimension = 0 if slice_dimensions is None else int(slice_dimensions[level])
        level_rows = scorer.cost.factor_rows
        indices = np.asarray(factor_indices, dtype=np.int64)
        current = values[:, level].copy()
        candidate = np.empty_like(current)
        correction = np.empty(len(rngs))
        conditionals, priors = [], []
        for chain, rng in enumerate(rngs):
            scatter_cholesky = _leave_one_out(
                values[chain], level, auxiliary[chain], item.huang_wand_df
            )
            precision = degrees * cho_solve(
                (scatter_cholesky, True), np.eye(item.dimension), check_finite=False
            )
            args = (
                current[chain],
                scales[level],
                precision,
                np.zeros(item.dimension),
                item.design[indices],
                indices,
                predictors[chain, indices],
                (compiled, "term", item.index, level),
            )
            chart = guide.components[0] if isinstance(guide, MixtureGuide) else guide
            if slice_dimension:
                conditionals.append(chart._conditional(args[0], *args[2:]))
                priors.append(_collapsed_prior(scatter_cholesky, degrees))
                continue
            if isinstance(guide, MixtureGuide) and rng.random() >= 0.8:
                candidate[chain], ratio = guide._independent_candidate(rng, *args)
            else:
                candidate[chain], ratio = chart._candidate(rng, *args)
            prior = _collapsed_prior(scatter_cholesky, degrees)
            correction[chain] = float(
                prior(candidate[chain]) - prior(current[chain]) + ratio
            )

        if slice_dimension:
            candidate, proposed, proposed_logs = _subspace_slice(
                scorer, rngs, current, conditionals, priors, slice_dimension,
                indices, item.design[indices], predictors[:, indices], logs[:, indices],
                kernel=f"term:{item.name}", stage=stage, executor=executor,
            )
        else:
            proposed = predictors[:, indices] + np.einsum(
                "fpi,ci->cfp", item.design[indices], candidate - current
            )
            proposed_logs, _ = _score_changed_panel(
                scorer,
                indices,
                proposed,
                predictors[:, indices],
                logs[:, indices],
                kernel=f"term:{item.name}",
                stage=stage,
                executor=executor,
            )
            ratios = np.sum(proposed_logs - logs[:, indices], axis=1) + correction
            if np.any(np.isnan(ratios)):
                raise FloatingPointError("collapsed endpoint correction is NaN")
        for chain, rng in enumerate(rngs):
            accepted[chain, level] = (
                True if slice_dimension else np.log(rng.random()) < min(0.0, ratios[chain])
            )
            if accepted[chain, level]:
                values[chain, level] = candidate[chain]
                predictors[chain, indices] = proposed[chain]
                logs[chain, indices] = proposed_logs[chain]
                # Only the reported displacement uses the old covariance.
                displacement = solve_triangular(
                    old_choleskies[chain],
                    candidate[chain] - current[chain],
                    lower=True,
                    check_finite=False,
                )
                squared_jump[chain, level] = (
                    float(displacement @ displacement) / item.dimension
                )
        if observe_level is not None:
            observe_level(
                item.index, level, slice_dimension, current, values[:, level].copy(),
                scorer.cost.factor_rows - level_rows,
            )
    for chain, rng in enumerate(rngs):
        cholesky = _sample_covariance_factor(
            rng, values[chain], auxiliary[chain], item.huang_wand_df
        )
        covariance[chain, item.covariance_slice] = _pack_covariance(cholesky)
    return GraphState._from_owned(
        state.fixed_values, effects, covariance, predictors, logs
    ), RandomTermStats(item.name, accepted, squared_jump, scorer.cost - before)
