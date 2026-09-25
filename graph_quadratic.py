"""Frozen value-only likelihood geometry with an exact endpoint correction.

The quadratic is a proposal device. It never replaces the target likelihood.
Each conditional reference combines frozen factor curvature with the *current*
Gaussian prior and neighboring predictors.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from numbers import Integral

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import logsumexp

from .graph_kernel import (
    _score_panel,
)


@dataclass(frozen=True)
class QuadraticGuide:
    anchors: np.ndarray
    gradients: np.ndarray
    precisions: np.ndarray
    _canonicalize: InitVar[bool] = True
    _blocks: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self, _canonicalize):
        for name in ("anchors", "gradients", "precisions"):
            object.__setattr__(
                self, name, np.array(getattr(self, name), dtype=float, copy=True)
            )
        f, p = self.anchors.shape
        if self.gradients.shape != (f, p) or self.precisions.shape != (f, p, p):
            raise ValueError("quadratic guide dimensions disagree")
        for value in (self.anchors, self.gradients, self.precisions):
            if not np.all(np.isfinite(value)):
                raise ValueError("quadratic guide must be finite")
        transposed = self.precisions.swapaxes(-1, -2)
        scale = np.maximum(1.0, np.max(abs(self.precisions), axis=(-1, -2)))
        asymmetry = np.max(abs(self.precisions - transposed), axis=(-1, -2))
        if np.any(asymmetry > 64.0 * np.finfo(float).eps * scale):
            raise ValueError("quadratic guide precision must be symmetric")
        if _canonicalize and np.any(asymmetry > 0.0):
            object.__setattr__(self, "precisions", 0.5 * (self.precisions + transposed))
        eigenvalues = np.linalg.eigvalsh(self.precisions)
        if np.any(
            eigenvalues
            < -1e-10 * np.maximum(1, np.max(abs(eigenvalues), axis=-1))[:, None]
        ):
            raise ValueError("quadratic guide precision must be positive semidefinite")
        affected = np.any(eigenvalues < 0.0, axis=1)
        if _canonicalize and np.any(affected):
            eigenvalues, vectors = np.linalg.eigh(self.precisions[affected])
            repaired = np.einsum(
                "fpi,fi,fqi->fpq", vectors, np.maximum(eigenvalues, 0.0), vectors
            )
            precision = self.precisions.copy()
            precision[affected] = 0.5 * (repaired + repaired.swapaxes(-1, -2))
            # Rebuilding unaffected factors can introduce negative roundoff
            # eigenvalues and make later construction change the guide again.
            diagonal = np.arange(p)
            for index in np.flatnonzero(affected):
                precision[index, diagonal, diagonal] += (
                    64.0 * np.finfo(float).eps * scale[index]
                )
            object.__setattr__(self, "precisions", precision)
        for value in (self.anchors, self.gradients, self.precisions):
            value.setflags(write=False)

    def to_record(self):
        return {
            name: getattr(self, name) for name in ("anchors", "gradients", "precisions")
        }

    @classmethod
    def from_record(cls, record):
        """Validate and freeze a saved guide without changing its numbers."""
        return cls(**record, _canonicalize=False)

    def block_log_correction(self, current, candidate, prior_mean, prior_cholesky):
        """Exact Gaussian-prior ratio when the reference does not cancel it."""
        shape = np.asarray(current).shape
        old = solve_triangular(
            prior_cholesky,
            (np.asarray(current) - prior_mean).reshape(-1, shape[-1]).T,
            lower=True,
            check_finite=False,
        )
        new = solve_triangular(
            prior_cholesky,
            (np.asarray(candidate) - prior_mean).reshape(-1, shape[-1]).T,
            lower=True,
            check_finite=False,
        )
        return (0.5 * np.sum((old - new) * (old + new), axis=0)).reshape(shape[:-1])

    def values(self, predictors, factors):
        delta = predictors - self.anchors[factors]
        return np.einsum(
            "...fp,fp->...f", delta, self.gradients[factors]
        ) - 0.5 * np.einsum(
            "...fp,fpq,...fq->...f", delta, self.precisions[factors], delta
        )

    def _geometry(self, key, design, factors):
        if key not in self._blocks:
            weighted = np.einsum("fpi,fpq->fiq", design, self.precisions[factors])
            precision = np.einsum("fip,fpj->ij", weighted, design)
            self._blocks[key] = (weighted, precision)
        return self._blocks[key]

    def _conditional(
        self, current, prior_precision, prior_mean, design, factors, predictors, key
    ):
        weighted, likelihood_precision = self._geometry(key, design, factors)
        # c is the LIVE contribution of all other blocks in this conditional.
        centered_other = (
            predictors - np.einsum("fpi,i->fp", design, current) - self.anchors[factors]
        )
        linear = (
            prior_precision @ prior_mean
            + np.einsum("fpi,fp->i", design, self.gradients[factors])
            - np.einsum("fip,fp->i", weighted, centered_other)
        )
        chol = np.linalg.cholesky(prior_precision + likelihood_precision)
        mean = cho_solve((chol, True), linear, check_finite=False)
        return mean, chol

    def _candidate(
        self,
        rng,
        current,
        scale,
        prior_precision,
        prior_mean,
        design,
        factors,
        predictors,
        key,
    ):
        mean, chol = self._conditional(
            current, prior_precision, prior_mean, design, factors, predictors, key
        )
        return self._reference_candidate(rng, current, scale, mean, chol)

    def _reference_candidate(self, rng, current, scale, mean, chol):
        standardized = chol.T @ (current - mean)
        old_radius = float(standardized @ standardized)
        if not np.isfinite(old_radius):
            raise FloatingPointError("Student reference radius is non-finite")
        # Five is the reference degrees of freedom, independent of HW nu.
        # Q^-1 is its scale matrix, not its (5/3)*Q^-1 marginal covariance.
        mixture_precision = rng.gamma(
            0.5 * (5.0 + current.size), scale=2.0 / (5.0 + old_radius)
        )
        if not np.isfinite(mixture_precision) or mixture_precision <= 0.0:
            raise FloatingPointError("Student reference gamma draw is invalid")
        innovation = solve_triangular(
            chol.T, rng.normal(size=current.size), lower=False, check_finite=False
        )
        innovation /= np.sqrt(mixture_precision)
        candidate = (
            mean + np.sqrt(1 - scale * scale) * (current - mean) + scale * innovation
        )
        correction = 0.0
        standardized = chol.T @ (candidate - mean)
        new_radius = float(standardized @ standardized)
        correction = (
            0.5
            * (5.0 + current.size)
            * (np.log1p(new_radius / 5.0) - np.log1p(old_radius / 5.0))
        )
        if not np.isfinite(correction):
            raise FloatingPointError("Student reference correction is non-finite")
        return candidate, float(correction)

    def fixed_candidates(self, compiled, state, rngs, block, scale):
        current = state.fixed_values[:, block.coefficient_slice]
        factors = block.affected_factors
        precision = cho_solve(
            (block.prior_cholesky, True), np.eye(block.dimension), check_finite=False
        )
        candidate = np.empty_like(current)
        correction = np.empty(len(rngs))
        for c, rng in enumerate(rngs):
            candidate[c], correction[c] = self._candidate(
                rng,
                current[c],
                scale,
                precision,
                block.prior_mean,
                block.design[factors],
                factors,
                state.predictors[c, factors],
                (compiled, "fixed", block.index),
            )
        return candidate, correction


@dataclass(frozen=True)
class MixtureGuide:
    """Local Student steps mixed with independent normalized-mixture jumps.

    Components combine incident factor charts by index; this is a mixture of
    complete block references, not a product of per-factor mixtures. Chart zero
    supplies the unchanged scalar transport geometry.
    """

    components: tuple[QuadraticGuide, ...]

    def __post_init__(self):
        components = tuple(self.components)
        if len(components) < 2 or any(
            not isinstance(component, QuadraticGuide)
            or component.anchors.shape != components[0].anchors.shape
            for component in components
        ):
            raise ValueError("mixture requires matching Student quadratic components")
        object.__setattr__(self, "components", components)

    @property
    def precisions(self):
        return self.components[0].precisions

    @property
    def _blocks(self):
        return self.components[0]._blocks

    def _geometry(self, *args):
        return self.components[0]._geometry(*args)

    def to_record(self):
        return {
            "components": tuple(component.to_record() for component in self.components),
        }

    fixed_candidates = QuadraticGuide.fixed_candidates
    block_log_correction = QuadraticGuide.block_log_correction

    @staticmethod
    def _log_components(value, conditionals):
        # Only constants shared by every component (dimension, dof) are omitted.
        result = np.empty(len(conditionals))
        for index, (mean, chol) in enumerate(conditionals):
            standardized = chol.T @ (value - mean)
            radius = float(standardized @ standardized)
            result[index] = np.log(np.diag(chol)).sum() - 0.5 * (
                5.0 + value.size
            ) * np.log1p(radius / 5.0)
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("Student mixture density is non-finite")
        return result

    def _candidate(
        self,
        rng,
        current,
        scale,
        prior_precision,
        prior_mean,
        design,
        factors,
        predictors,
        key,
    ):
        # Each branch has its own invariant reference and exact MH correction.
        # The local branch constructs only chart zero's conditional geometry.
        if rng.random() < 0.8:
            return self.components[0]._candidate(
                rng,
                current,
                scale,
                prior_precision,
                prior_mean,
                design,
                factors,
                predictors,
                key,
            )
        return self._independent_candidate(
            rng,
            current,
            scale,
            prior_precision,
            prior_mean,
            design,
            factors,
            predictors,
            key,
        )

    def _independent_candidate(
        self,
        rng,
        current,
        scale,
        prior_precision,
        prior_mean,
        design,
        factors,
        predictors,
        key,
    ):
        # Every chart uses the SAME held complement at both endpoints.
        conditionals = tuple(
            component._conditional(
                current, prior_precision, prior_mean, design, factors, predictors, key
            )
            for component in self.components
        )
        old_total = logsumexp(self._log_components(current, conditionals))
        selected = int(rng.integers(len(self.components)))
        mean, chol = conditionals[selected]
        # Marginal Student draw: the gamma law does not condition on current.
        mixture_precision = rng.gamma(2.5, scale=0.4)
        if not np.isfinite(mixture_precision) or mixture_precision <= 0.0:
            raise FloatingPointError("Student mixture gamma draw is invalid")
        candidate = mean + solve_triangular(
            chol.T, rng.normal(size=current.size), lower=False, check_finite=False
        ) / np.sqrt(mixture_precision)
        new_total = logsumexp(self._log_components(candidate, conditionals))
        return candidate, float(old_total - new_total)


def fit_quadratic(compiled, scorer, state, executor=None, *, components=4):
    """Fit K endpoint charts, using 2*K*p**2 new rows per factor.

    Central values are cached. All signed coordinate and mixed probes for a
    factor share a callback. Nonfinite probe sets give a constant guide for
    that factor. Negative-curvature directions and their gradient components
    are discarded, ensuring a proper reference with the proper Gaussian prior.
    All component probes share a callback. K=1 retains the existing best-chain
    chart and arithmetic; K>1 is supported only by the Student mixture.
    """
    if (
        not isinstance(components, Integral)
        or isinstance(components, (bool, np.bool_))
        or not 1 <= components <= len(state.predictors)
    ):
        raise ValueError("components must be between one and the available state count")
    f, p = compiled.factor_count, compiled.response_count
    factors = np.arange(f)
    best = (
        np.argmax(state.factor_log_likelihood, axis=0)[None]
        if components == 1
        else np.argsort(-state.factor_log_likelihood, axis=0, kind="stable")[
            :components
        ]
    )
    anchors = state.predictors[best, factors].copy()
    base = state.factor_log_likelihood[best, factors]
    fitted, _ = _fit_at_anchors(
        scorer, factors, anchors, base, executor,
        kernel="quadratic:construction", stage="construction",
    )
    return fitted[0] if components == 1 else MixtureGuide(fitted)


def fit_factor_quadratics(scorer, factors, anchors, base, executor=None):
    """One chart per selected factor, charging exactly 2*p**2 rows per factor.

    Anchors and their exact cached likelihood values come from paid training
    endpoints. Return the subset chart and which factors had finite probes.
    """
    factors = np.asarray(factors, dtype=np.int64)
    anchors, base = np.asarray(anchors), np.asarray(base)
    if anchors.ndim != 2 or base.shape != (len(factors),) or len(anchors) != len(factors):
        raise ValueError("selective chart anchors and cached values disagree")
    fitted, finite = _fit_at_anchors(
        scorer, factors, anchors[None], base[None], executor,
        kernel="quadratic:refresh", stage="warmup",
    )
    return fitted[0], finite[0]


def _fit_at_anchors(scorer, factors, anchors, base, executor, *, kernel, stage):
    components, f, p = anchors.shape
    steps = 0.01 * np.maximum(1.0, abs(anchors))
    offsets = []
    for j in range(p):
        for sign in (1, -1):
            offset = np.zeros(p)
            offset[j] = sign
            offsets.append(offset)
    for j in range(p):
        for k in range(j):
            for sj, sk in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                offset = np.zeros(p)
                offset[j], offset[k] = sj, sk
                offsets.append(offset)
    probes = anchors[:, None] + np.asarray(offsets)[None, :, None, :] * steps[:, None]
    values = _score_panel(
        scorer,
        factors,
        probes.reshape(-1, f, p),
        kernel=kernel,
        stage=stage,
        executor=executor,
    ).reshape(components, len(offsets), f)
    fitted = tuple(
        _fit_probes(anchors[index], base[index], steps[index], values[index])
        for index in range(components)
    )
    return fitted, np.all(np.isfinite(values), axis=1)


def _fit_probes(anchors, base, steps, values):
    f, p = anchors.shape
    finite = np.all(np.isfinite(values), axis=0)
    values = np.where(finite[None], values, base[None])
    gradient = np.empty((f, p))
    precision = np.zeros((f, p, p))
    for j in range(p):
        plus, minus = values[2 * j : 2 * j + 2]
        gradient[:, j] = (plus - minus) / (2 * steps[:, j])
        precision[:, j, j] = -(plus - 2 * base + minus) / steps[:, j] ** 2
    position = 2 * p
    for j in range(p):
        for k in range(j):
            pp, pm, mp, mm = values[position : position + 4]
            precision[:, j, k] = precision[:, k, j] = -(pp - pm - mp + mm) / (
                4 * steps[:, j] * steps[:, k]
            )
            position += 4
    eigenvalues, vectors = np.linalg.eigh(precision)
    positive = eigenvalues > 0
    precision = np.einsum(
        "fpi,fi,fqi->fpq", vectors, np.maximum(eigenvalues, 0), vectors
    )
    gradient = np.einsum(
        "fpi,fi->fp", vectors, positive * np.einsum("fpi,fp->fi", vectors, gradient)
    )
    return QuadraticGuide(anchors, gradient, precision)
