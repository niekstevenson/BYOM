"""Selectively refine likelihood charts from already-paid proposal evidence.

This controller adapts only when its caller requests an update. The sampler
uses it during discarded warmup and freezes the resulting guide for retention.
Residual prediction loss is a refitting diagnostic, not a guarantee of ESS.
"""

import numpy as np

from .graph_quadratic import (
    MixtureGuide,
    QuadraticGuide,
    fit_factor_quadratics,
)


def _components(guide):
    return guide.components if isinstance(guide, MixtureGuide) else (guide,)


def _difference(chart, factor, old, new):
    """Quadratic difference without subtracting arbitrary chart constants."""
    direction = new - old
    midpoint = 0.5 * (new + old) - chart.anchors[factor]
    return np.sum(
        direction * (chart.gradients[factor] - midpoint @ chart.precisions[factor]),
        axis=-1,
    )


def _loss(residual):
    # Hard support failures are counted separately. Bound finite extreme tails
    # so a few floor-valued proposals cannot determine every chart replacement.
    return np.square(np.clip(residual, -20.0, 20.0))


class GuideController:
    """Bounded deterministic paid-pair history and warmup refit decisions."""

    capacity = 256
    minimum_pairs = 32

    def __init__(self, compiled, guide, chains):
        self.guide = guide
        self.chains = int(chains)
        factors, dimension = compiled.factor_count, compiled.response_dimension
        self.predictors = np.zeros((factors, self.capacity, 2, dimension))
        self.logs = np.zeros((factors, self.capacity, 2))
        self.count = np.zeros(factors, dtype=np.int64)
        self.position = np.zeros(factors, dtype=np.int64)
        self.seen = np.zeros(factors, dtype=np.int64)
        self.checked = np.zeros(factors, dtype=np.int64)
        self.unsupported = np.zeros(factors, dtype=np.int64)
        self.persistent = np.zeros(factors, dtype=np.int64)
        self.attempts = np.zeros(factors, dtype=np.int64)
        self.accepted = np.zeros(factors, dtype=np.int64)
        self.promoted = np.zeros(factors, dtype=np.int64)
        self.nonfinite_probes = np.zeros(factors, dtype=np.int64)
        self.residual_quantile = np.zeros(factors)
        self.movement = np.zeros(factors)
        self.old_loss = np.zeros(factors)
        self.new_loss = np.zeros(factors)
        self.updates = 0
        self.last_sweep = -1
        self.events = []

    def observe(self, factors, old_predictors, new_predictors, old_logs, new_logs):
        """Observe scored endpoints, including rejected and unsupported proposals."""
        old, new = np.asarray(old_predictors), np.asarray(new_predictors)
        left, right = np.asarray(old_logs), np.asarray(new_logs)
        factors = np.asarray(factors, dtype=np.int64)
        if old.shape != new.shape or old.ndim != 3 or old.shape[:2] != left.shape:
            raise ValueError("guide observations have inconsistent endpoint shapes")
        if right.shape != left.shape or len(factors) != old.shape[1]:
            raise ValueError("guide observations have inconsistent factor scores")
        for column, factor in enumerate(factors):
            changed = np.any(old[:, column] != new[:, column], axis=-1)
            finite = np.isfinite(left[:, column]) & np.isfinite(right[:, column])
            finite &= np.all(np.isfinite(old[:, column]), axis=-1)
            finite &= np.all(np.isfinite(new[:, column]), axis=-1)
            self.unsupported[factor] += np.count_nonzero(changed & ~finite)
            rows = np.flatnonzero(changed & finite)
            if not len(rows):
                continue
            self.seen[factor] += len(rows)
            # A single callback can be larger than the whole retained window.
            rows = rows[-self.capacity :]
            slots = (self.position[factor] + np.arange(len(rows))) % self.capacity
            self.predictors[factor, slots, 0] = old[rows, column]
            self.predictors[factor, slots, 1] = new[rows, column]
            self.logs[factor, slots, 0] = left[rows, column]
            self.logs[factor, slots, 1] = right[rows, column]
            self.position[factor] = (self.position[factor] + len(rows)) % self.capacity
            self.count[factor] = min(self.capacity, self.count[factor] + len(rows))

    def _pairs(self, factor):
        size = self.count[factor]
        start = self.position[factor] if size == self.capacity else 0
        indices = (start + np.arange(size)) % self.capacity
        return self.predictors[factor, indices], self.logs[factor, indices]

    def update(self, compiled, scorer, state, executor, sweep):
        """Fit only persistently mismatched factors; validate before replacement."""
        if sweep <= self.last_sweep:
            return self.guide
        self.last_sweep = int(sweep)
        self.updates += 1
        charts = _components(self.guide)
        selected, anchors, bases, validation, promotions = [], [], [], [], []
        for factor in range(compiled.factor_count):
            if (
                self.count[factor] < self.minimum_pairs
                or self.seen[factor] - self.checked[factor] < self.minimum_pairs
            ):
                continue
            self.checked[factor] = self.seen[factor]
            pairs, logs = self._pairs(factor)
            old, new = pairs[:, 0], pairs[:, 1]
            residual = (
                logs[:, 1] - logs[:, 0] - _difference(charts[0], factor, old, new)
            )
            scale = np.maximum(
                np.diag(charts[0].precisions[factor]),
                1.0 / np.square(1.0 + abs(charts[0].anchors[factor])),
            )
            movement = np.sum(np.square(new - old) * scale, axis=-1)
            self.residual_quantile[factor] = np.quantile(abs(residual), 0.75)
            self.movement[factor] = np.median(movement)
            mismatch = (
                self.residual_quantile[factor] > 0.5 and self.movement[factor] > 0.01
            )
            self.persistent[factor] = self.persistent[factor] + 1 if mismatch else 0
            if self.persistent[factor] < 2:
                continue
            # Training and validation contain distinct paid endpoint pairs.
            # They are serially dependent MCMC observations, not an IID test set.
            held_old, held_new = old[1::2], new[1::2]
            held_delta = np.diff(logs[1::2], axis=1)[:, 0]
            if len(charts) > 1:
                losses = [
                    float(
                        np.mean(
                            _loss(
                                held_delta
                                - _difference(chart, factor, held_old, held_new)
                            )
                        )
                    )
                    for chart in charts
                ]
                best_chart = 1 + int(np.argmin(losses[1:]))
                if losses[best_chart] < 0.8 * losses[0]:
                    promotions.append((factor, best_chart))
                    self.old_loss[factor], self.new_loss[factor] = (
                        losses[0],
                        losses[best_chart],
                    )
                    continue
            training = np.arange(0, len(pairs), 2)
            best = training[np.argmax(logs[training, 0])]
            selected.append(factor)
            anchors.append(old[best])
            bases.append(logs[best, 0])
            validation.append((held_old, held_new, held_delta))

        if not selected and not promotions:
            return self.guide
        indices = np.asarray(selected, dtype=np.int64)
        finite = np.empty(0, dtype=bool)
        if selected:
            observer = getattr(scorer, "proposal_observer", None)
            scorer.proposal_observer = None
            try:
                candidate, finite = fit_factor_quadratics(
                    scorer, indices, np.asarray(anchors), np.asarray(bases), executor
                )
            finally:
                scorer.proposal_observer = observer
            self.attempts[indices] += 1
            self.persistent[indices] = 0
            self.nonfinite_probes[indices] += ~finite
        buffers = [
            {
                name: getattr(chart, name).copy()
                for name in ("anchors", "gradients", "precisions")
            }
            for chart in charts
        ]
        for factor, source in promotions:
            # A factorwise swap retains the complete existing bank for free.
            for name in buffers[0]:
                buffers[0][name][factor] = getattr(charts[source], name)[factor]
                buffers[source][name][factor] = getattr(charts[0], name)[factor]
            self.promoted[factor] += 1
            self.persistent[factor] = self.count[factor] = self.position[factor] = 0
        accepted = []
        for local, factor in enumerate(selected):
            if not finite[local]:
                continue
            old, new, delta = validation[local]
            existing = np.stack(
                [
                    _loss(delta - _difference(chart, factor, old, new))
                    for chart in charts
                ]
            )
            proposed = _loss(delta - _difference(candidate, local, old, new))
            self.old_loss[factor] = np.mean(existing[0])
            self.new_loss[factor] = np.mean(proposed)
            if not self.new_loss[factor] < 0.8 * self.old_loss[factor]:
                continue
            for name in buffers[0]:
                buffers[0][name][factor] = getattr(candidate, name)[local]
            if len(charts) > 1:
                # Preserve former chart zero explicitly, then keep old charts
                # with the best incremental coverage of validation pair deltas.
                retained, available = [0], list(range(1, len(charts)))
                covered = np.minimum(proposed, existing[0])
                while len(retained) < len(charts) - 1:
                    chosen = min(
                        available,
                        key=lambda index: np.mean(np.minimum(covered, existing[index])),
                    )
                    retained.append(chosen)
                    available.remove(chosen)
                    covered = np.minimum(covered, existing[chosen])
                for slot, source in enumerate(retained, start=1):
                    for name in buffers[slot]:
                        buffers[slot][name][factor] = getattr(charts[source], name)[
                            factor
                        ]
            self.accepted[factor] += 1
            accepted.append(factor)
            # New evidence must diagnose the installed guide before another fit.
            self.count[factor] = self.position[factor] = 0
        if accepted or promotions:
            fitted = tuple(
                QuadraticGuide(**data, _canonicalize=False) for data in buffers
            )
            self.guide = MixtureGuide(fitted) if len(fitted) > 1 else fitted[0]
        self.events.append(
            {
                "sweep": int(sweep),
                "attempted": selected,
                "accepted": accepted,
                "old_loss": self.old_loss[indices].tolist(),
                "candidate_loss": self.new_loss[indices].tolist(),
                "finite_probes": finite.tolist(),
                "promoted": [factor for factor, _ in promotions],
                "promoted_components": [source for _, source in promotions],
                "promotion_old_loss": [
                    float(self.old_loss[factor]) for factor, _ in promotions
                ],
                "promotion_new_loss": [
                    float(self.new_loss[factor]) for factor, _ in promotions
                ],
            }
        )
        self.events = self.events[-64:]
        return self.guide

    def to_record(self):
        return {key: value for key, value in self.__dict__.items() if key != "guide"}

    @classmethod
    def from_record(cls, compiled, guide, chains, record):
        output = cls(compiled, guide, chains)
        if set(record) != set(output.to_record()) or record["chains"] != chains:
            raise ValueError("guide controller checkpoint fields do not match")
        for key, value in record.items():
            expected = getattr(output, key)
            if isinstance(expected, np.ndarray):
                value = np.asarray(value)
                if value.shape != expected.shape or value.dtype != expected.dtype:
                    raise ValueError(
                        "guide controller checkpoint dimensions do not match"
                    )
                value = value.copy()
            setattr(output, key, value)
        return output

    def diagnostics(self):
        return {
            "scope": "paid-pair quadratic prediction error; not an ESS guarantee",
            "updates": self.updates,
            "supported_pairs": self.seen.tolist(),
            "unsupported_pairs": self.unsupported.tolist(),
            "residual_q75": self.residual_quantile.tolist(),
            "median_scaled_movement": self.movement.tolist(),
            "refit_attempts": self.attempts.tolist(),
            "refit_accepted": self.accepted.tolist(),
            "chart_promotions": self.promoted.tolist(),
            "nonfinite_probe_sets": self.nonfinite_probes.tolist(),
            "events": list(self.events),
        }
