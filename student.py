"""Robust multivariate Student references for held-group construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import lgamma
from numbers import Integral

import numpy as np
from scipy.linalg import solve_triangular

from .model import Array, frozen


@dataclass(frozen=True, slots=True, eq=False)
class StudentTComponent:
    """One normalized multivariate Student-t component.

    ``scale`` is the conventional Student-t scale matrix, so its ordinary
    covariance is ``nu / (nu - 2) * scale``.
    """

    mean: Array
    scale: Array
    degrees_of_freedom: float = 5.0
    _cholesky: Array = field(init=False, repr=False, compare=False)
    _log_determinant: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        degrees = float(self.degrees_of_freedom)
        if mean.ndim != 1 or scale.shape != (mean.size, mean.size):
            raise ValueError("Student-t parameters have incompatible shapes")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
            raise ValueError("Student-t parameters must be finite")
        if not np.allclose(scale, scale.T, atol=1.0e-12):
            raise ValueError("Student-t scale must be symmetric")
        if not np.isfinite(degrees) or degrees <= 2.0:
            raise ValueError("Student-t degrees of freedom must exceed two")
        cholesky = np.linalg.cholesky(0.5 * (scale + scale.T))
        object.__setattr__(self, "mean", frozen(mean))
        object.__setattr__(self, "scale", frozen(scale))
        object.__setattr__(self, "degrees_of_freedom", degrees)
        object.__setattr__(self, "_cholesky", frozen(cholesky))
        object.__setattr__(
            self,
            "_log_determinant",
            float(2.0 * np.log(np.diag(cholesky)).sum()),
        )

    @property
    def dimension(self) -> int:
        return self.mean.size

    def logpdf(self, values: Array) -> Array:
        rows = np.atleast_2d(np.asarray(values, dtype=float))
        whitened = solve_triangular(
            self._cholesky,
            (rows - self.mean).T,
            lower=True,
            check_finite=False,
        ).T
        quadratic = np.einsum("ij,ij->i", whitened, whitened)
        degrees = self.degrees_of_freedom
        dimension = self.dimension
        normalizer = (
            lgamma(0.5 * (degrees + dimension))
            - lgamma(0.5 * degrees)
            - 0.5 * (dimension * np.log(degrees * np.pi) + self._log_determinant)
        )
        return normalizer - 0.5 * (degrees + dimension) * np.log1p(quadratic / degrees)

    def conditional_gaussian(
        self, rng: np.random.Generator, current: Array
    ) -> tuple[Array, Array]:
        """Draw the exact Gaussian scale augmentation conditional on ``current``."""

        value = np.asarray(current, dtype=float)
        whitened = solve_triangular(
            self._cholesky,
            value - self.mean,
            lower=True,
            check_finite=False,
        )
        quadratic = float(whitened @ whitened)
        shape = 0.5 * (self.degrees_of_freedom + self.dimension)
        rate = 0.5 * (self.degrees_of_freedom + quadratic)
        precision = float(rng.gamma(shape=shape, scale=1.0 / rate))
        if not np.isfinite(precision) or precision <= 0.0:
            raise FloatingPointError("Student-t conditional precision is invalid")
        return self.mean, self._cholesky / np.sqrt(precision)


def fit_robust_student_t_component(
    samples: Array,
    *,
    reference_covariance: Array,
    degrees_of_freedom: float = 5.0,
    shrinkage: float = 0.02,
    maximum_iterations: int = 50,
) -> StudentTComponent:
    """Fit a fixed-degree multivariate Student-t by robust EM.

    The ordinary reference covariance supplies a small generic shrinkage
    target and a positive-definite floor.  Initialization and every update
    use only affine-equivariant means and covariance matrices; transforming
    both samples and reference therefore transforms the fitted component in
    the same way (up to floating-point error).  No likelihood is evaluated.
    """

    values = np.asarray(samples, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("robust Student-t fitting needs at least two rows")
    if not np.all(np.isfinite(values)):
        raise ValueError("robust Student-t fitting rows must be finite")
    degrees = float(degrees_of_freedom)
    if not np.isfinite(degrees) or degrees <= 2.0:
        raise ValueError("Student-t degrees of freedom must exceed two")
    shrink = float(shrinkage)
    if not np.isfinite(shrink) or not 0.0 < shrink < 1.0:
        raise ValueError("robust covariance shrinkage must lie in (0, 1)")
    if (
        not isinstance(maximum_iterations, Integral)
        or isinstance(maximum_iterations, (bool, np.bool_))
        or maximum_iterations < 1
    ):
        raise ValueError("maximum_iterations must be a positive integer")
    dimension = values.shape[1]
    reference = np.asarray(reference_covariance, dtype=float)
    if reference.shape != (dimension, dimension) or not np.all(np.isfinite(reference)):
        raise ValueError("robust Student-t reference covariance has the wrong shape")
    reference = 0.5 * (reference + reference.T)
    np.linalg.cholesky(reference)
    reference_scale = reference * (degrees - 2.0) / degrees

    center = values.mean(axis=0)
    residual = values - center
    covariance = residual.T @ residual / max(1, values.shape[0] - 1)
    scale = covariance * (degrees - 2.0) / degrees
    scale = (1.0 - shrink) * scale + shrink * reference_scale
    scale += 1.0e-10 * reference_scale
    for _ in range(int(maximum_iterations)):
        scale = 0.5 * (scale + scale.T)
        cholesky = np.linalg.cholesky(scale)
        whitened = solve_triangular(
            cholesky,
            (values - center).T,
            lower=True,
            check_finite=False,
        ).T
        quadratic = np.einsum("ij,ij->i", whitened, whitened)
        weights = (degrees + dimension) / (degrees + quadratic)
        updated_center = np.sum(weights[:, None] * values, axis=0) / weights.sum()
        updated_residual = values - updated_center
        updated_scale = (
            (updated_residual.T * weights) @ updated_residual / values.shape[0]
        )
        updated_scale = (
            (1.0 - shrink) * updated_scale
            + shrink * reference_scale
            + 1.0e-10 * reference_scale
        )
        center, scale = updated_center, updated_scale
    return StudentTComponent(center, 0.5 * (scale + scale.T), degrees)
