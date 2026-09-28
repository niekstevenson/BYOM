"""Learn factorwise likelihood charts from already-paid proposal endpoints.

The bounded histories include rejected proposals. Regression and chart selection
make no likelihood calls; each frozen-guide transition still uses its ordinary
exact correction. History-dependent online adaptation has no general convergence
guarantee here, and prediction overlap is only a proxy for sampler efficiency.
"""

from copy import deepcopy

import numpy as np
from scipy.optimize import minimize_scalar

from .graph_quadratic import MixtureGuide, QuadraticGuide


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
    # A bounded, continuous penalty in the natural units of log MH correction.
    # This symmetric overlap proxy is not an acceptance or ESS estimate.
    return -np.expm1(-np.abs(residual))


def _regression(chart, factor, pairs, logs):
    """Fit a ridge update to quadratic differences, then project curvature PSD.

    Column scaling removes coordinate units. GCV chooses the ridge strength,
    including the unchanged chart and the unregularized fit as endpoints. Its
    IID motivation is only heuristic for these dependent proposal observations.
    """
    anchor = chart.anchors[factor]
    direction = pairs[:, 1] - pairs[:, 0]
    midpoint = 0.5 * (pairs[:, 1] + pairs[:, 0]) - anchor
    dimension = direction.shape[1]
    left, right = np.triu_indices(dimension)
    design = np.concatenate(
        (
            direction,
            -(direction[:, left] * midpoint[:, right]
              + midpoint[:, left] * direction[:, right])
            * np.where(left == right, 0.5, 1.0),
        ),
        axis=1,
    )
    residual = (logs[:, 1] - logs[:, 0]
                - _difference(chart, factor, pairs[:, 0], pairs[:, 1]))
    if not np.all(np.isfinite(design)) or not np.all(np.isfinite(residual)):
        raise ValueError("paid quadratic regression requires finite differences")
    scales = np.sqrt(np.mean(np.square(design), axis=0))
    scales = np.where(scales > 0.0, scales, 1.0)
    design = design / scales
    u, singular, vt = np.linalg.svd(design, full_matrices=False)
    tolerance = np.finfo(float).eps * max(design.shape) * singular[0]
    present = singular > tolerance
    singular, u, vt = singular[present], u[:, present], vt[present]
    projected = u.T @ residual
    norm = float(residual @ residual)
    orthogonal = residual - u @ projected
    remainder = float(orthogonal @ orthogonal)
    count = len(residual)
    singular_scale = float(singular[0] ** 2) if len(singular) else 1.0
    squares = np.square(singular) / singular_scale

    def criterion(penalty):
        shrink = squares / (squares + penalty)
        freedom = float(shrink.sum())
        denominator = count - freedom
        if denominator <= np.finfo(float).eps * count:
            return np.inf
        error = remainder + float(np.square((1.0 - shrink) * projected).sum())
        return error * count / denominator ** 2

    # The numerical search range is relative to the largest singular value.
    # Zero and infinity are explicit endpoints, not imposed ridge penalties.
    bound = -np.log(np.finfo(float).eps)
    optimum = minimize_scalar(
        lambda log_penalty: criterion(np.exp(log_penalty)),
        bounds=(-bound, bound), method="bounded",
    )
    penalty, gcv = min(
        ((np.inf, norm / count),
         (0.0, criterion(0.0)),
         (float(np.exp(optimum.x)), float(optimum.fun))),
        key=lambda pair: pair[1],
    )
    if np.isinf(penalty):
        coefficients = np.zeros(design.shape[1])
        freedom = 0.0
    else:
        weights = singular / (np.square(singular) + penalty * singular_scale)
        coefficients = (vt.T @ (weights * projected)) / scales
        freedom = float((squares / (squares + penalty)).sum())
    gradient = chart.gradients[factor] + coefficients[:dimension]
    precision = chart.precisions[factor].copy()
    precision[left, right] += coefficients[dimension:]
    precision[right, left] = precision[left, right]
    negative_curvature = 0
    if not np.isinf(penalty):
        values, vectors = np.linalg.eigh(precision)
        negative_curvature = int(np.count_nonzero(values < 0.0))
        precision = (vectors * np.maximum(values, 0.0)) @ vectors.T
        precision = 0.5 * (precision + precision.T)
    candidate = QuadraticGuide(
        anchor[None], gradient[None], precision[None], _canonicalize=False,
    )
    return candidate, {
        "ridge_penalty": None if np.isinf(penalty) else penalty * singular_scale,
        "unchanged_ridge_endpoint": bool(np.isinf(penalty)),
        "design_rank": len(singular),
        "effective_parameters": freedom,
        "gcv": float(gcv),
        "negative_curvature_directions": negative_curvature,
    }


class GuideController:
    """Local fitting, prospective selection, and durable factorwise coverage.

    Recent pairs fit a shadow chart. Only later proposals can promote it. A
    separate bounded geometric archive chooses the companion charts to retain;
    it is deliberately not a global training distribution for one quadratic.
    """

    capacity = 256
    minimum_pairs = 4  # Minimum local regression sample size, not a quality gate.

    def __init__(self, compiled, guide, chains, seed=0):
        self.guide = guide
        self.chains = int(chains)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 49201]))
        factors, dimension = compiled.factor_count, compiled.response_dimension
        self.predictors = np.zeros((factors, self.capacity, 2, dimension))
        self.logs = np.zeros((factors, self.capacity, 2))
        # A reservoir represents the entire next window, not only its last
        # proposals. It supplies prospective evidence and new archive entries.
        self.window_predictors = np.zeros_like(self.predictors)
        self.window_logs = np.zeros_like(self.logs)
        self.window_count = np.zeros(factors, dtype=np.int64)
        self.window_seen = np.zeros(factors, dtype=np.int64)
        self.window_start = np.zeros(factors, dtype=np.int64)
        self.archive_predictors = np.zeros_like(self.predictors)
        self.archive_logs = np.zeros_like(self.logs)
        self.archive_count = np.zeros(factors, dtype=np.int64)
        self.archive_center = np.zeros((factors, dimension))
        self.archive_scale = np.ones((factors, dimension))
        self.archive_initialized = np.zeros(factors, dtype=bool)
        self.pending_anchors = np.zeros((factors, dimension))
        self.pending_gradients = np.zeros((factors, dimension))
        self.pending_precisions = np.zeros((factors, dimension, dimension))
        self.pending_ready = np.zeros(factors, dtype=bool)
        self.pending_seen = np.zeros(factors, dtype=np.int64)
        self.pending_sweep = np.full(factors, -1, dtype=np.int64)
        self.pending_fit = [None] * factors
        self.count = np.zeros(factors, dtype=np.int64)
        self.position = np.zeros(factors, dtype=np.int64)
        self.seen = np.zeros(factors, dtype=np.int64)
        self.checked = np.zeros(factors, dtype=np.int64)
        self.unsupported = np.zeros(factors, dtype=np.int64)
        self.attempts = np.zeros(factors, dtype=np.int64)
        self.accepted = np.zeros(factors, dtype=np.int64)
        self.promoted = np.zeros(factors, dtype=np.int64)
        self.prospective_rows = np.zeros(factors, dtype=np.int64)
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
            # Standard reservoir sampling, vectorized over this callback. When
            # two arrivals choose the same slot, the later arrival wins.
            arrivals = self.window_seen[factor] + np.arange(len(rows))
            choices = np.floor(self.rng.random(len(rows)) * (arrivals + 1)).astype(np.int64)
            choices = np.where(arrivals < self.capacity, arrivals, choices)
            eligible = np.flatnonzero(choices < self.capacity)
            if len(eligible):
                _, reversed_index = np.unique(choices[eligible][::-1], return_index=True)
                retained = eligible[::-1][reversed_index]
                self.window_predictors[factor, choices[retained], 0] = old[rows[retained], column]
                self.window_predictors[factor, choices[retained], 1] = new[rows[retained], column]
                self.window_logs[factor, choices[retained], 0] = left[rows[retained], column]
                self.window_logs[factor, choices[retained], 1] = right[rows[retained], column]
            self.window_seen[factor] += len(rows)
            self.window_count[factor] = min(self.capacity, self.window_seen[factor])
            self.seen[factor] += len(rows)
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

    def _archive(self, factor, pairs, logs):
        """Compress old and new evidence by bounded geometric coverage.

        Fixed robust scales prevent the metric itself from forgetting a region.
        Bounded midpoint/direction coordinates stop arbitrarily remote rejected
        points from winning merely through their distance. Greedy max-min
        coverage costs at most a 512-by-512 distance matrix at a window boundary.
        This is a coverage witness set, not posterior-weighted training data.
        """
        if not self.archive_initialized[factor]:
            endpoints = pairs.reshape(-1, pairs.shape[-1])
            center = np.median(endpoints, axis=0)
            scale = np.median(np.abs(endpoints - center), axis=0)
            fallback = np.max(np.abs(endpoints - center), axis=0)
            self.archive_center[factor] = center
            self.archive_scale[factor] = np.where(scale > 0.0, scale, np.where(fallback > 0.0, fallback, 1.0))
            self.archive_initialized[factor] = True
        count = self.archive_count[factor]
        pairs = np.concatenate((self.archive_predictors[factor, :count], pairs))
        logs = np.concatenate((self.archive_logs[factor, :count], logs))
        midpoint = (0.5 * pairs[:, 0] + 0.5 * pairs[:, 1]
                    - self.archive_center[factor]) / self.archive_scale[factor]
        direction = (pairs[:, 1] - pairs[:, 0]) / self.archive_scale[factor]
        # Reversing an edge supplies the same quadratic information.
        axis = np.argmax(np.abs(direction), axis=1)
        sign = np.where(direction[np.arange(len(direction)), axis] < 0.0, -1.0, 1.0)
        geometry = np.concatenate((np.arctan(midpoint), np.arctan(direction * sign[:, None])), axis=1)
        # Exact duplicate geometry cannot improve coverage. Keep its older
        # witness, which also prevents repeated rejection from filling memory.
        _, unique = np.unique(geometry, axis=0, return_index=True)
        unique.sort()
        pairs, logs, geometry = pairs[unique], logs[unique], geometry[unique]
        if len(pairs) > self.capacity:
            norm = np.sum(np.square(geometry), axis=1)
            distance = np.maximum(norm[:, None] + norm[None, :] - 2.0 * (geometry @ geometry.T), 0.0)
            selected = [int(np.argmin(norm))]
            nearest = distance[selected[0]].copy()
            nearest[selected[0]] = -np.inf
            while len(selected) < self.capacity:
                index = int(np.argmax(nearest))
                selected.append(index)
                nearest = np.minimum(nearest, distance[index])
                nearest[selected] = -np.inf
            pairs, logs = pairs[selected], logs[selected]
        self.archive_count[factor] = len(pairs)
        self.archive_predictors[factor, :len(pairs)] = pairs
        self.archive_logs[factor, :len(logs)] = logs
        return pairs, logs

    def update(self, compiled, scorer, state, executor, sweep, *, stage="warmup"):
        """Learn and select charts using paid data only, in either sampling phase."""
        if stage not in ("warmup", "production"):
            raise ValueError("guide update needs a valid sampling phase")
        if sweep <= self.last_sweep:
            return self.guide
        self.last_sweep = int(sweep)
        self.updates += 1
        charts = _components(self.guide)
        buffers = [
            {name: getattr(chart, name).copy()
             for name in ("anchors", "gradients", "precisions")}
            for chart in charts
        ]
        event = {"sweep": int(sweep), "stage": stage,
                 "extra_likelihood_rows": 0, "factors": []}
        changed = False
        for factor in range(compiled.factor_count):
            if self.count[factor] < self.minimum_pairs or self.seen[factor] == self.checked[factor]:
                continue
            self.checked[factor] = self.seen[factor]
            pairs, logs = self._pairs(factor)
            future_count = int(self.window_count[factor])
            future_pairs = self.window_predictors[factor, :future_count]
            future_logs = self.window_logs[factor, :future_count]
            archive_pairs, archive_logs = self._archive(factor, future_pairs, future_logs)
            archive_delta = archive_logs[:, 1] - archive_logs[:, 0]
            archive_existing = np.stack([
                _loss(archive_delta - _difference(chart, factor, archive_pairs[:, 0], archive_pairs[:, 1]))
                for chart in charts
            ])
            archive_before = float(np.mean(np.min(archive_existing, axis=0)))
            archive_after = archive_before
            old, new = future_pairs[:, 0], future_pairs[:, 1]
            delta = future_logs[:, 1] - future_logs[:, 0]
            existing = np.stack(
                [_loss(delta - _difference(chart, factor, old, new)) for chart in charts]
            )
            prospective = bool(self.pending_ready[factor])
            candidate = None
            proposed = None
            candidate_birth = int(self.pending_sweep[factor]) if prospective else None
            candidate_fit = self.pending_fit[factor] if prospective else None
            if prospective:
                if self.window_start[factor] < self.pending_seen[factor]:
                    raise ValueError("guide candidate validation overlaps its training history")
                candidate = QuadraticGuide(
                    self.pending_anchors[factor:factor + 1],
                    self.pending_gradients[factor:factor + 1],
                    self.pending_precisions[factor:factor + 1], _canonicalize=False,
                )
                proposed = _loss(delta - _difference(candidate, 0, old, new))
                losses = np.concatenate((existing, proposed[None]), axis=0)
                self.prospective_rows[factor] += future_count
            else:
                losses = existing
            # Only genuinely later pairs can select a shadow regression. A
            # bootstrap draw supplies soft relative selection without a fixed
            # required improvement; these are not calibrated posterior odds.
            weights = self.rng.exponential(size=len(delta))
            weights /= weights.sum()
            selected = int(np.argmin(losses @ weights))
            install = selected != 0
            self.old_loss[factor] = np.mean(existing[0])
            self.new_loss[factor] = np.mean(proposed) if prospective else self.old_loss[factor]
            base_chart, base_factor = charts[0], factor
            if install:
                changed = True
                if selected < len(charts):
                    for name in buffers[0]:
                        buffers[0][name][factor] = getattr(charts[selected], name)[factor]
                        buffers[selected][name][factor] = getattr(charts[0], name)[factor]
                    self.promoted[factor] += 1
                    base_chart = charts[selected]
                else:
                    for name in buffers[0]:
                        buffers[0][name][factor] = getattr(candidate, name)[0]
                    base_chart, base_factor = candidate, 0
                    archive_proposed = _loss(archive_delta - _difference(
                        candidate, 0, archive_pairs[:, 0], archive_pairs[:, 1],
                    ))
                    covered = archive_proposed.copy()
                    if len(charts) > 1:
                        # Retain companions for historical geometric coverage,
                        # rather than judging their survival on today's cloud.
                        retained, available = [], list(range(len(charts)))
                        while len(retained) < len(charts) - 1:
                            choice = min(available, key=lambda j: np.mean(np.minimum(covered, archive_existing[j])))
                            retained.append(choice)
                            available.remove(choice)
                            covered = np.minimum(covered, archive_existing[choice])
                        for slot, source in enumerate(retained, start=1):
                            for name in buffers[slot]:
                                buffers[slot][name][factor] = getattr(charts[source], name)[factor]
                    archive_after = float(np.mean(covered))
                    self.accepted[factor] += 1
            # Fit a new shadow from recent local data only. Its first eligible
            # validation proposal arrives after this update, including resume.
            pending, fit = _regression(base_chart, base_factor, pairs, logs)
            self.attempts[factor] += 1
            self.pending_anchors[factor] = pending.anchors[0]
            self.pending_gradients[factor] = pending.gradients[0]
            self.pending_precisions[factor] = pending.precisions[0]
            self.pending_ready[factor] = True
            self.pending_seen[factor] = self.seen[factor]
            self.pending_sweep[factor] = sweep
            self.pending_fit[factor] = fit
            event["factors"].append({
                "factor": factor, "paid_pairs": len(pairs),
                "training_pairs": len(pairs), "validation_pairs": future_count if prospective else 0,
                "prospective_count": future_count if prospective else 0,
                "prospective_seen": int(self.window_seen[factor]) if prospective else 0,
                "candidate_created_sweep": candidate_birth,
                "pending_created_sweep": int(sweep),
                "archive_pairs": len(archive_pairs),
                "archive_coverage_loss_before": archive_before,
                "archive_coverage_loss_after": archive_after,
                "old_loss": float(self.old_loss[factor]),
                "candidate_loss": float(self.new_loss[factor]) if prospective else None,
                "selected_component": selected, "installed": bool(install),
                "selected_loss": float(np.mean(losses[selected])),
                "regression_selected": prospective and selected == len(charts),
                "candidate_fit": candidate_fit, **fit,
            })
            self.window_count[factor] = 0
            self.window_seen[factor] = 0
            self.window_start[factor] = self.seen[factor]
        if changed:
            fitted = tuple(QuadraticGuide(**data, _canonicalize=False) for data in buffers)
            self.guide = MixtureGuide(fitted) if len(fitted) > 1 else fitted[0]
        self.events.append(event)
        self.events = self.events[-64:]
        return self.guide

    def to_record(self):
        record = {key: value for key, value in self.__dict__.items() if key not in ("guide", "rng")}
        record["rng_state"] = deepcopy(self.rng.bit_generator.state)
        return record

    @classmethod
    def from_record(cls, compiled, guide, chains, record):
        output = cls(compiled, guide, chains)
        if set(record) != set(output.to_record()) or record["chains"] != chains:
            raise ValueError("guide controller checkpoint fields do not match")
        for key, value in record.items():
            if key == "rng_state":
                output.rng.bit_generator.state = deepcopy(value)
                continue
            expected = getattr(output, key)
            if isinstance(expected, np.ndarray):
                value = np.asarray(value)
                if value.shape != expected.shape or value.dtype != expected.dtype:
                    raise ValueError("guide controller checkpoint dimensions do not match")
                value = value.copy()
            setattr(output, key, value)
        return output

    def diagnostics(self):
        return {
            "scope": "prospective paid-pair selection and historical geometric coverage; not ESS",
            "pair_capacity_per_factor": self.capacity,
            "archive_capacity_per_factor": self.capacity,
            "prospective_capacity_per_factor": self.capacity,
            "archive_pairs": self.archive_count.tolist(),
            "prospective_pair_rows": self.prospective_rows.tolist(),
            "pending_created_sweep": self.pending_sweep.tolist(),
            "updates": self.updates,
            "paid_pair_rows": self.seen.tolist(),
            "unsupported_pairs": self.unsupported.tolist(),
            "regression_attempts": self.attempts.tolist(),
            "regression_installed": self.accepted.tolist(),
            "chart_promotions": self.promoted.tolist(),
            "extra_likelihood_rows": 0,
            "events": list(self.events),
        }
