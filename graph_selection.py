"""Learn local transition choices from discarded, fully charged windows.

The reward is a multi-lag mixing proxy, not an ESS estimate. Decisions are
pooled across chains and held fixed throughout a window. Retention uses a
fixed mixture learned in warm-up; none of its probabilities depend on the
current state. No likelihood is called by this controller.
"""

from copy import deepcopy

import numpy as np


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


class LocalController:
    window = 64

    def __init__(self, compiled, chains, seed):
        self.compiled = compiled
        self.chains = chains
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 73183]))
        self.completed_windows = 0
        self.sweeps = 0
        self.frozen = False
        self.history = []
        self.terms = []
        self.projections = []
        for term in compiled.terms:
            choices = np.asarray(
                sorted(
                    {
                        0,
                        max(1, term.dimension // 4),
                        max(1, term.dimension // 2),
                        term.dimension,
                    }
                )
            )
            shape = (term.levels, len(choices))
            feature_count = (
                2 * term.dimension + term.dimension * (term.dimension - 1) // 2
            )
            self.terms.append(
                dict(
                    choices=choices,
                    methods=np.zeros(term.levels, dtype=int),
                    visits=np.zeros(shape, dtype=int),
                    scores=np.zeros(shape),
                    rates=np.zeros(shape),
                    probabilities=np.eye(len(choices))[
                        np.zeros(term.levels, dtype=int)
                    ],
                    rows=np.zeros(term.levels),
                    mh_updates=np.zeros(term.levels, dtype=int),
                    trace=[],
                    centers=None,
                    choleskies=None,
                    feature_count=0,
                    feature_sum=np.zeros((term.levels, feature_count)),
                    feature_sumsq=np.zeros((term.levels, feature_count)),
                    movement=np.zeros((*shape, 3, feature_count)),
                    row_rates=np.zeros(shape),
                    production_updates=np.zeros(shape, dtype=int),
                    production_rows=np.zeros(shape, dtype=np.int64),
                )
            )
            self.projections.append(
                tuple(
                    np.linalg.pinv(
                        term.design[np.asarray(indices)].reshape(-1, term.dimension)
                    )
                    for indices in term.level_factors
                )
            )

    def methods(self):
        if self.frozen:
            for record in self.terms:
                record["methods"] = np.asarray(
                    [
                        self.rng.choice(record["choices"], p=p)
                        for p in record["probabilities"]
                    ]
                )
        return {
            term.name: record["methods"]
            for term, record in zip(self.compiled.terms, self.terms)
        }

    def observe_level(self, term, level, dimension, current, updated, factor_rows):
        record = self.terms[term]
        if self.frozen:
            arm = int(np.flatnonzero(record["choices"] == dimension)[0])
            record["production_updates"][level, arm] += self.chains
            record["production_rows"][level, arm] += factor_rows
        else:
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
        previous_rows = getattr(self, "previous_rows", 0.0)
        overhead = max(0.0, total_rows - (local_rows - previous_rows))
        incidence = sum(
            len(indices)
            for term in self.compiled.terms
            for indices in term.level_factors
        )
        for term, record, projections in zip(
            self.compiled.terms, self.terms, self.projections
        ):
            features = []
            for level, (indices, projection) in enumerate(
                zip(term.level_factors, projections)
            ):
                predictor = state.predictors[:, np.asarray(indices)].reshape(
                    self.chains, -1
                )
                features.append(predictor @ projection.T)
                record["rows"][level] += overhead * len(indices) / max(1, incidence)
            record["trace"].append(np.stack(features, axis=1))
        self.previous_rows = sum(float(r["rows"].sum()) for r in self.terms)
        self.sweeps += 1

    def update(self, sweep, *, final=False):
        if self.frozen:
            return
        if not self.sweeps:
            self.frozen = final
            return
        if not final and self.sweeps < self.window:
            return
        event = {"sweep": sweep, "window_sweeps": self.sweeps, "terms": {}}
        for term, record in zip(self.compiled.terms, self.terms):
            choices = record["choices"]
            if self.sweeps >= 32:
                traces = np.stack(record["trace"])
                if record["centers"] is None:
                    references = [
                        _reference(traces[:, :, level]) for level in range(term.levels)
                    ]
                    record["centers"] = np.stack([x[0] for x in references])
                    record["choleskies"] = np.stack([x[1] for x in references])
                count = self.sweeps * self.chains
                record["feature_count"] += count
                for level, method in enumerate(record["methods"]):
                    arm = int(np.flatnonzero(choices == method)[0])
                    features = _features(
                        traces[:, :, level],
                        record["centers"][level],
                        record["choleskies"][level],
                    )
                    record["feature_sum"][level] += features.sum(axis=(0, 1))
                    record["feature_sumsq"][level] += np.square(features).sum(
                        axis=(0, 1)
                    )
                    movement = np.stack(
                        [
                            np.mean(
                                np.square(features[lag:] - features[:-lag]), axis=(0, 1)
                            )
                            / (2 * lag)
                            for lag in (1, 4, 16)
                        ]
                    )
                    rows_per_step = record["rows"][level] / count
                    gain = 1.0 if record["visits"][level, arm] == 0 else 0.5
                    record["movement"][level, arm] += gain * (
                        movement - record["movement"][level, arm]
                    )
                    record["row_rates"][level, arm] += gain * (
                        rows_per_step - record["row_rates"][level, arm]
                    )
                    record["visits"][level, arm] += 1
                    variance = np.maximum(
                        record["feature_sumsq"][level] / record["feature_count"]
                        - np.square(
                            record["feature_sum"][level] / record["feature_count"]
                        ),
                        1e-12,
                    )
                    for previous in np.flatnonzero(record["visits"][level]):
                        rate = _rate(record["movement"][level, previous], variance)
                        record["rates"][level, previous] = rate
                        record["scores"][level, previous] = rate / max(
                            record["row_rates"][level, previous], 1e-12
                        )
            visits, scores = record["visits"], record["scores"]
            relative = scores / np.maximum(scores[:, :1], 1e-12)
            # Pool ratios across levels of the same term, with an individual
            # level retaining most of its evidence after repeated trials.
            pooled = np.ones(len(choices))
            for arm in range(1, len(choices)):
                observed = (visits[:, 0] > 0) & (visits[:, arm] > 0)
                if np.any(observed):
                    pooled[arm] = np.median(relative[observed, arm])
            evidence = np.exp(
                (
                    visits * np.log(np.maximum(relative, 1e-12))
                    + np.log(np.maximum(pooled, 1e-12))
                )
                / (visits + 1)
            )
            # A noisy 14% gain is not qualitatively different from a 16% gain.
            # Shrink uncertain arms but retain a small exploration component.
            confidence = visits / (visits + 2.0)
            weights = (
                (0.2 / (len(choices) - 1))
                * confidence
                * np.exp(3.0 * np.clip(np.log(np.maximum(evidence, 1e-12)), -4.0, 4.0))
            )
            weights[:, 0] = 0.8
            probabilities = 0.78 * weights / weights.sum(axis=1, keepdims=True)
            probabilities += 0.02 / len(choices)
            probabilities[:, 0] += 0.2
            record["probabilities"] = probabilities
            event["terms"][term.name] = dict(
                dimensions=choices.tolist(),
                selected_dimensions=record["methods"].tolist(),
                visits=visits.tolist(),
                scores=scores.tolist(),
                probabilities=probabilities.tolist(),
            )
            if not final:
                methods = np.zeros(term.levels, dtype=int)
                for level in range(term.levels):
                    # Persistent slow motion invites trials. Occasional
                    # scheduled trials also revisit apparently easy levels.
                    slow = record["rates"][level, 0] < 0.08
                    needs_trial = slow and np.min(visits[level]) < 2
                    explore = needs_trial or (self.completed_windows + level) % 4 == 0
                    if explore:
                        least = np.flatnonzero(visits[level] == visits[level].min())
                        arm = int(least[(self.completed_windows + level) % len(least)])
                    else:
                        arm = int(self.rng.choice(len(choices), p=probabilities[level]))
                    methods[level] = choices[arm]
                record["methods"] = methods
            record["rows"].fill(0)
            record["trace"].clear()
        self.history.append(event)
        self.completed_windows += 1
        self.sweeps = 0
        self.previous_rows = 0.0
        if final:
            self.frozen = True

    def to_record(self):
        return dict(
            terms=deepcopy(self.terms),
            history=deepcopy(self.history),
            completed_windows=self.completed_windows,
            sweeps=self.sweeps,
            previous_rows=getattr(self, "previous_rows", 0.0),
            frozen=self.frozen,
            rng_state=deepcopy(self.rng.bit_generator.state),
        )

    @classmethod
    def from_record(cls, compiled, chains, seed, record):
        result = cls(compiled, chains, seed)
        result.terms = deepcopy(record["terms"])
        result.history = deepcopy(record["history"])
        for name in ("completed_windows", "sweeps", "previous_rows", "frozen"):
            setattr(result, name, record[name])
        result.rng.bit_generator.state = deepcopy(record["rng_state"])
        return result

    def diagnostics(self):
        return dict(
            window=self.window,
            frozen=self.frozen,
            windows=self.completed_windows,
            history=deepcopy(self.history),
            terms={
                term.name: {
                    key: record[key].tolist()
                    for key in (
                        "choices",
                        "visits",
                        "scores",
                        "probabilities",
                        "production_updates",
                        "production_rows",
                    )
                }
                for term, record in zip(self.compiled.terms, self.terms)
            },
        )
