"""Learn local transition choices from fully charged sampling windows.

The reward is a multi-lag mixing proxy, not an ESS estimate. Decisions are
pooled across chains. Online learning holds each selected method fixed within
its window. Frozen
learning instead draws from its fixed mixture each sweep. No likelihood is
called by this controller; uncertainty here is a selection heuristic, not
posterior uncertainty about ESS.
"""

from copy import deepcopy

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln, ndtr, stdtrit


def _reference(trace):
    center = trace.mean(axis=(0, 1))
    centered = trace - center
    covariance = np.einsum("tci,tcj->ij", centered, centered) / np.prod(trace.shape[:2])
    diagonal = np.maximum(np.diag(covariance), 1e-12)
    covariance = 0.9 * covariance + 0.1 * np.diag(diagonal)
    return center, np.linalg.cholesky(covariance + np.diag(diagonal * 1e-8))


def _features(trace, center, chol):
    shape = trace.shape
    white = np.linalg.solve(chol, (trace - center).reshape(-1, shape[-1]).T).T.reshape(
        shape
    )
    left, right = np.triu_indices(shape[-1], k=1)
    return np.concatenate(
        (white, np.square(white), white[..., left] * white[..., right]), axis=-1
    )


def _rate(movement, variance):
    # The same feature scales are used for every arm, including windows in
    # which a feature is trapped. Even lags and quadratic features prevent
    # deterministic sign flips from scoring well through lag-one jumps alone.
    rates = movement / np.maximum(variance, 1e-12)
    return float(
        np.quantile(np.exp(np.mean(np.log(np.maximum(rates, 1e-12)), axis=0)), 0.2)
    )


def _mixing_rate(trace):
    """Standalone diagnostic used by the focused reflection check."""
    if len(trace) < 32:
        return 0.0
    features = _features(trace, *_reference(trace))
    movement = np.stack(
        [
            np.mean(np.square(features[lag:] - features[:-lag]), axis=(0, 1))
            / (2 * lag)
            for lag in (1, 4, 16)
        ]
    )
    return _rate(movement, features.var(axis=(0, 1)))


def _combine_moments(count, mean, m2, samples):
    """Merge window rewards without counting shared chains as replicates."""
    batch_mean = np.mean(samples)
    batch_count = len(samples)
    total = count + batch_count
    delta = batch_mean - mean
    return (
        total,
        mean + delta * batch_count / total,
        m2 + np.sum(np.square(samples - batch_mean))
        + delta * delta * count * batch_count / total,
    )


def _pooled_moments(count, mean, m2):
    total = int(np.sum(count))
    if total == 0:
        return 0, 0.0, 0.0
    average = float(np.sum(count * mean) / total)
    scatter = float(np.sum(m2 + count * np.square(mean - average)))
    return total, average, scatter / max(1, total - 1)


def _variance_prior(counts, m2):
    """Fit an inverse-chi-square prior using within-cell residuals only.

    Unequal residual degrees of freedom enter the marginal likelihood. The
    common-variance boundary is fitted explicitly, not a large fixed prior.
    """
    replicated = counts > 1
    if np.count_nonzero(replicated) < 2:
        return None
    degrees = counts[replicated] - 1.0
    scatter = m2[replicated]
    pooled = float(scatter.sum() / degrees.sum())
    if pooled <= 0.0:
        return None
    # Relative scaling avoids fitting numerical bounds in reward units.
    scatter = np.maximum(scatter / pooled, degrees * np.finfo(float).eps)
    variances = scatter / degrees
    lower = max(float(variances.min()), np.finfo(float).eps)
    upper = max(float(variances.max()), lower)
    common_loss = 0.5 * float(scatter.sum())

    def profile(heterogeneity):
        prior_df = 1.0 / heterogeneity - 1.0
        def score(log_scale):
            scale = np.exp(log_scale)
            return float(np.sum(degrees * (variances - scale)
                                / (scatter + prior_df * scale)))
        log_scale = (np.log(lower) if lower == upper else
                     brentq(score, np.log(lower), np.log(upper)))
        scale = np.exp(log_scale)
        half = prior_df / 2.0
        log_density = (gammaln(half + degrees / 2.0) - gammaln(half)
                       - degrees / 2.0 * (np.log(half) + log_scale)
                       - (half + degrees / 2.0)
                       * np.log1p(scatter / (prior_df * scale)))
        return -float(log_density.sum()), prior_df, float(scale * pooled)

    fit = minimize_scalar(lambda value: profile(value)[0],
                          bounds=(0.0, 1.0), method="bounded")
    loss, prior_df, scale = profile(fit.x)
    if not fit.success or loss >= common_loss:
        prior_df, scale = np.inf, pooled
    return prior_df, scale


def _reward_uncertainty(counts, means, m2):
    """Return mean locations, normal/t scales, degrees and fitted variance prior."""
    _, mean, variance = _pooled_moments(counts, means, m2)
    locations, errors = means.copy(), np.zeros_like(means)
    degrees = np.full(means.shape, np.inf)
    prior = _variance_prior(counts, m2)
    for arm in range(counts.shape[1]):
        pooled_n, pooled_mean, pooled_variance = _pooled_moments(
            counts[:, arm], means[:, arm], m2[:, arm])
        for level in range(len(counts)):
            n = counts[level, arm]
            if n:
                if prior is None:
                    local_variance = m2[level, arm] / (n - 1) if n > 1 else variance
                elif np.isinf(prior[0]):
                    local_variance = prior[1]
                else:
                    degrees[level, arm] = prior[0] + n - 1
                    local_variance = (prior[0] * prior[1] + m2[level, arm]) / degrees[level, arm]
                errors[level, arm] = np.sqrt(max(0.0, local_variance) / n)
            else:
                # An untried level remains a new replicate, not a precise
                # estimate of the mean across other levels.
                locations[level, arm] = pooled_mean if pooled_n else mean
                errors[level, arm] = np.sqrt(max(0.0, pooled_variance if pooled_n else variance))
    return locations, errors, degrees, prior


def _filter_rewards(observations, shape, drift):
    """Normalized diffuse filter: process variance h, noise variance 1-h.

    Cell variance is a multiplicative scale integrated out after filtering.
    Flat initial cell means consume the first observation without a likelihood
    contribution. Each tuple contains time, dimensions[G], and rewards[G].
    """
    count = np.zeros(shape, dtype=int)
    location = np.zeros(shape)
    variance = np.zeros(shape)
    scatter = np.zeros(shape)
    log_determinant = np.zeros(shape)
    last = np.zeros(shape)
    noise = 1.0 - drift
    levels = np.arange(shape[0])
    for time, dimensions, rewards in observations:
        index = (levels, np.asarray(dimensions, dtype=int))
        values = np.asarray(rewards, dtype=float)
        old_count = count[index]
        repeated = old_count > 0
        repeated_index = (levels[repeated], index[1][repeated])
        if np.any(repeated):
            age = time - last[repeated_index]
            if np.any(age <= 0):
                raise ValueError("Each cell's observation times must increase")
            predicted = variance[repeated_index] + drift * age
            innovation_variance = predicted + noise
            innovation = values[repeated] - location[repeated_index]
            scatter[repeated_index] += innovation**2 / innovation_variance
            log_determinant[repeated_index] += np.log(innovation_variance)
            location[repeated_index] += predicted / innovation_variance * innovation
            variance[repeated_index] = predicted * noise / innovation_variance
        first_index = (levels[~repeated], index[1][~repeated])
        location[first_index] = values[~repeated]
        variance[first_index] = noise
        count[index] += 1
        last[index] = time
    return dict(count=count, location=location, variance=variance, scatter=scatter,
                log_determinant=log_determinant, last=last)


def _innovation_loss(state, prior):
    """Integrated diffuse Gaussian likelihood in original reward units.

    The omitted Gaussian constants depend only on observation counts. The
    residual chi-square density's powers of SSE must NOT be included here.
    """
    repeated = state["count"] > 1
    degrees = state["count"][repeated] - 1.0
    scatter = state["scatter"][repeated]
    determinant = float(state["log_determinant"][repeated].sum())
    prior_df, scale = prior
    if np.isinf(prior_df):
        return 0.5 * (float(np.sum(degrees * np.log(scale) + scatter / scale)) + determinant)
    half = prior_df / 2.0
    density = (gammaln(half + degrees / 2.0) - gammaln(half)
               - degrees / 2.0 * (np.log(half) + np.log(scale))
               - (half + degrees / 2.0) * np.log1p(scatter / (prior_df * scale)))
    return -float(density.sum()) + 0.5 * determinant


def _ordinary_moments(observations, shape):
    count = np.zeros(shape, dtype=int)
    mean, m2 = np.zeros(shape), np.zeros(shape)
    levels = np.arange(shape[0])
    for _, dimensions, rewards in observations:
        index = (levels, np.asarray(dimensions, dtype=int))
        count[index] += 1
        difference = rewards - mean[index]
        mean[index] += difference / count[index]
        m2[index] += difference * (rewards - mean[index])
    return count, mean, m2


def _dynamic_uncertainty(observations, shape, now, *, predictive=False):
    """Fit past-only drift and return latent-current or future-reward t scales.

    Never-observed cells retain v5's separate pooled prediction heuristic.
    Before residual variance is identifiable the complete v5 rule is retained.
    """
    observations = list(observations)
    counts, means, m2 = _ordinary_moments(observations, shape)
    location, scale, degrees, stationary_prior = _reward_uncertainty(counts, means, m2)
    if predictive:
        scale *= np.sqrt(1.0 + counts)
    if stationary_prior is None:
        return dict(location=location, scale=scale, df=degrees, prior=None, drift=0.0,
                    counts=counts,
                    stationary_loss=None, fitted_loss=None)
    candidates = {}

    def evaluate(drift):
        key = float(drift)
        if key not in candidates:
            state = _filter_rewards(observations, shape, key)
            prior = _variance_prior(state["count"], state["scatter"])
            loss = np.inf if prior is None else _innovation_loss(state, prior)
            candidates[key] = (loss, state, prior)
        return candidates[key][0]

    stationary_loss = evaluate(0.0)
    evaluate(1.0)
    fit = minimize_scalar(evaluate, bounds=(0.0, 1.0), method="bounded")
    if fit.success:
        evaluate(fit.x)
    drift = min(candidates, key=lambda value: candidates[value][0])
    loss, state, prior = candidates[drift]
    observed = counts > 0
    if np.any(now < state["last"][observed]):
        raise ValueError("Prediction time precedes an observation")
    predicted_variance = state["variance"] + drift * (now - state["last"])
    if predictive:
        predicted_variance += 1.0 - drift
    location[observed] = state["location"][observed]
    if np.isinf(prior[0]):
        scale[observed] = np.sqrt(predicted_variance[observed] * prior[1])
        degrees[observed] = np.inf
    else:
        degrees[observed] = prior[0] + counts[observed] - 1
        posterior_scale = ((prior[0] * prior[1] + state["scatter"][observed])
                           / degrees[observed])
        scale[observed] = np.sqrt(predicted_variance[observed] * posterior_scale)
    return dict(location=location, scale=scale, df=degrees, prior=prior, drift=drift,
                counts=counts,
                stationary_loss=stationary_loss, fitted_loss=loss)


class LocalController:
    # Four times the largest reward lag gives each lag multiple comparisons.
    initial_window = 64

    def __init__(self, compiled, chains, seed):
        self.compiled, self.chains = compiled, chains
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 73183]))
        self.completed_windows = self.sweeps = self.total_sweeps = 0
        self.window = self.deadline = self.initial_window
        self.previous_rows = 0.0
        self.stage = "warmup"
        self.frozen = False
        self.history, self.terms, self.projections = [], [], []
        for term in compiled.terms:
            choices = np.arange(term.dimension + 1)
            shape = (term.levels, len(choices))
            features = 2 * term.dimension + term.dimension * (term.dimension - 1) // 2
            probabilities = np.zeros(shape)
            probabilities[:, 0] = 1.0
            self.terms.append(dict(
                choices=choices, methods=np.zeros(term.levels, dtype=int),
                visits=np.zeros(shape, dtype=int), scores=np.zeros(shape),
                reward_count=np.zeros(shape, dtype=int), reward_mean=np.zeros(shape),
                reward_m2=np.zeros(shape), uncertainty=np.zeros(shape),
                probabilities=probabilities, rows=np.zeros(term.levels),
                mh_updates=np.zeros(term.levels, dtype=int), trace=[],
                centers=None, choleskies=None,
                feature_variance=np.zeros((term.levels, features)),
                production_updates=np.zeros(shape, dtype=int),
                production_rows=np.zeros(shape, dtype=np.int64), reward_observations=[],
                current_scores=np.zeros(shape),
            ))
            self.projections.append(tuple(
                np.linalg.pinv(term.design[np.asarray(indices)].reshape(-1, term.dimension))
                for indices in term.level_factors
            ))

    def begin_production(self):
        """Switch reporting phase without resetting a partial learning window."""
        self.stage = "production"

    def _draw_methods(self, record):
        record["methods"] = np.asarray([
            self.rng.choice(record["choices"], p=p) for p in record["probabilities"]
        ])

    def methods(self):
        if self.frozen:
            for record in self.terms:
                self._draw_methods(record)
        return {term.name: record["methods"] for term, record in zip(self.compiled.terms, self.terms)}

    def observe_level(self, term, level, dimension, current, updated, factor_rows):
        record = self.terms[term]
        if self.stage == "production":
            # Choices are the natural integer dimensions, including MH at zero.
            record["production_updates"][level, dimension] += self.chains
            record["production_rows"][level, dimension] += factor_rows
        if not self.frozen:
            record["rows"][level] += factor_rows
            record["mh_updates"][level] += dimension == 0

    def scale_gain(self, name):
        for term, record in zip(self.compiled.terms, self.terms):
            if term.name == name:
                return np.maximum(record["mh_updates"], 1.0) ** -0.6
        raise KeyError(name)

    def observe_sweep(self, state, total_rows):
        if self.frozen:
            return
        local_rows = sum(float(r["rows"].sum()) for r in self.terms)
        overhead = max(0.0, total_rows - (local_rows - self.previous_rows))
        incidence = sum(len(indices) for term in self.compiled.terms for indices in term.level_factors)
        for term, record, projections in zip(self.compiled.terms, self.terms, self.projections):
            features = []
            for level, (indices, projection) in enumerate(zip(term.level_factors, projections)):
                predictor = state.predictors[:, np.asarray(indices)].reshape(self.chains, -1)
                features.append(predictor @ projection.T)
                record["rows"][level] += overhead * len(indices) / max(1, incidence)
            record["trace"].append(np.stack(features, axis=1))
        self.previous_rows = sum(float(r["rows"].sum()) for r in self.terms)
        self.sweeps += 1
        self.total_sweeps += 1

    def _score_window(self, term, record):
        traces = np.stack(record["trace"])
        first_window = record["centers"] is None
        if first_window:
            references = [_reference(traces[:, :, level]) for level in range(term.levels)]
            record["centers"] = np.stack([x[0] for x in references])
            record["choleskies"] = np.stack([x[1] for x in references])
        count = self.sweeps * self.chains
        window_rewards = []
        for level, arm in enumerate(record["methods"]):
            features = _features(traces[:, :, level], record["centers"][level], record["choleskies"][level])
            if first_window:
                # Scalar reward histories cannot be rescored after changing
                # feature scales. Fix their units with the reference geometry.
                record["feature_variance"][level] = features.var(axis=(0, 1))
            variance = record["feature_variance"][level]
            movement = np.stack([
                np.mean(np.square(features[lag:] - features[:-lag]), axis=0) / (2 * lag)
                for lag in (1, 4, 16)
            ])
            rows_per_step = max(record["rows"][level] / count, 1e-12)
            rewards = np.asarray([
                np.log(max(_rate(movement[:, chain], variance) / rows_per_step, 1e-12))
                for chain in range(self.chains)
            ])
            n, mean, m2 = _combine_moments(
                record["reward_count"][level, arm], record["reward_mean"][level, arm],
                # Chains share the learning conditions. Average within a
                # window, then estimate uncertainty between window averages.
                record["reward_m2"][level, arm], np.asarray([rewards.mean()]),
            )
            record["reward_count"][level, arm] = n
            record["reward_mean"][level, arm] = mean
            record["reward_m2"][level, arm] = m2
            window_rewards.append(float(rewards.mean()))
            record["visits"][level, arm] += 1
            record["scores"][level, arm] = np.exp(mean)

        record["reward_observations"].append((
            float(self.completed_windows), record["methods"].copy(), np.asarray(window_rewards)))

    def _allocation(self, record):
        counts, means, m2 = (record[key] for key in ("reward_count", "reward_mean", "reward_m2"))
        n = int(counts.sum())
        arms = len(record["choices"])
        if not n:
            return np.full(counts.shape, 1.0 / arms)
        fitted = _dynamic_uncertainty(record["reward_observations"], counts.shape,
                                      float(self.completed_windows))
        locations, errors, degrees, prior = (fitted[key] for key in ("location", "scale", "df", "prior"))
        record["drift"] = fitted["drift"]
        record["current_scores"] = np.exp(locations)
        record["uncertainty"] = errors
        record["variance_prior"] = (None if prior is None else dict(
            degrees=None if np.isinf(prior[0]) else prior[0], scale=prior[1]))
        # Numerical integration resolution only; no temperature or reward power.
        standardized = self.rng.normal(size=(256, *counts.shape))
        finite = np.isfinite(degrees)
        # Quantile coupling preserves the controller's RNG draw schedule.
        probabilities = np.clip(ndtr(standardized[:, finite]),
                                np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        standardized[:, finite] = stdtrit(degrees[finite], probabilities)
        simulated = locations[None] + errors[None] * standardized
        ties = simulated == simulated.max(axis=-1, keepdims=True)
        winners = np.argmax(np.where(ties, self.rng.random(simulated.shape), -1.0), axis=-1)
        probabilities = np.stack([
            np.bincount(winners[:, level], minlength=arms) / len(winners)
            for level in range(len(counts))
        ])
        exploration = 1.0 / (1.0 + self.completed_windows)
        return (1.0 - exploration) * probabilities + exploration / arms

    def update(self, sweep, *, final=False, stage="warmup"):
        if self.frozen:
            return
        self.stage = stage
        if not self.sweeps:
            self.frozen = final
            return
        if not final and self.sweeps < self.window:
            return
        self.completed_windows += 1
        event = dict(sweep=sweep, stage=stage, window_sweeps=self.sweeps,
                     exploration=1.0 / (1.0 + self.completed_windows), terms={})
        for term, record in zip(self.compiled.terms, self.terms):
            if self.sweeps >= 32:
                self._score_window(term, record)
            record["probabilities"] = self._allocation(record)
            event["terms"][term.name] = dict(
                dimensions=record["choices"].tolist(), selected_dimensions=record["methods"].tolist(),
                visits=record["visits"].tolist(), scores=record["scores"].tolist(),
                uncertainty=record["uncertainty"].tolist(), probabilities=record["probabilities"].tolist(),
                variance_prior=record.get("variance_prior"), drift=record.get("drift", 0.0),
                current_scores=record["current_scores"].tolist(),
            )
            if not final:
                self._draw_methods(record)
            record["rows"].fill(0)
            record["trace"].clear()
        self.history.append(event)
        self.sweeps = 0
        self.previous_rows = 0.0
        self.frozen = final
        if not final:
            base = self.initial_window + self.completed_windows
            self.window = base + int(self.rng.integers(0, int(np.sqrt(base)) + 1))
            self.deadline = self.total_sweeps + self.window

    def to_record(self):
        return dict(terms=deepcopy(self.terms), history=deepcopy(self.history),
                    completed_windows=self.completed_windows, sweeps=self.sweeps,
                    total_sweeps=self.total_sweeps, window=self.window, deadline=self.deadline,
                    previous_rows=self.previous_rows, stage=self.stage, frozen=self.frozen,
                    rng_state=deepcopy(self.rng.bit_generator.state))

    @classmethod
    def from_record(cls, compiled, chains, seed, record):
        result = cls(compiled, chains, seed)
        result.terms = deepcopy(record["terms"])
        result.history = deepcopy(record["history"])
        for name in ("completed_windows", "sweeps", "total_sweeps", "window", "deadline",
                     "previous_rows", "stage", "frozen"):
            setattr(result, name, record[name])
        result.rng.bit_generator.state = deepcopy(record["rng_state"])
        return result

    def diagnostics(self):
        return dict(window=self.window, deadline=self.deadline, stage=self.stage,
                    frozen=self.frozen, windows=self.completed_windows,
                    history=deepcopy(self.history), terms={
                        term.name: {key: record[key].tolist() for key in (
                            "choices", "visits", "scores", "current_scores", "uncertainty", "probabilities",
                            "production_updates", "production_rows")}
                        for term, record in zip(self.compiled.terms, self.terms)
                    })
