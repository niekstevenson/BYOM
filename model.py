"""Model declaration and Huang--Wand geometry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular
from scipy.special import gammaln, multigammaln
from scipy.stats import invwishart

from .covariance import pack_covariance, unpack_covariance

Array = NDArray[np.float64]


def frozen(values: Array) -> Array:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class Site:
    """One deterministic vectorized black-box likelihood."""

    name: str
    log_likelihood: Callable[[Array], Array]
    observation_count: int = 1

    def __post_init__(self) -> None:
        if not self.name or not callable(self.log_likelihood):
            raise ValueError("a site needs a name and callable log_likelihood")
        if (
            not isinstance(self.observation_count, Integral)
            or isinstance(self.observation_count, (bool, np.bool_))
            or self.observation_count < 1
        ):
            raise ValueError("observation_count must be a positive integer")
        object.__setattr__(self, "observation_count", int(self.observation_count))


@dataclass(frozen=True, slots=True)
class HuangWandModel:
    """Full-covariance Gaussian hierarchy on unconstrained local vectors."""

    sites: tuple[Site, ...]
    parameter_names: tuple[str, ...]
    mean_prior_mean: Array
    mean_prior_covariance: Array
    huang_wand_df: float = 2.0
    huang_wand_scale: Array | float = 1.0
    mean_prior_cholesky: Array = field(init=False, repr=False, compare=False)
    geometry: GaussianHierarchy = field(init=False, repr=False, compare=False)
    prior: HuangWandPrior = field(init=False, repr=False, compare=False)
    _huang_wand_constant: float = field(init=False, repr=False, compare=False)
    _partial_columns: Array = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        sites = tuple(self.sites)
        names = tuple(self.parameter_names)
        dimension = len(names)
        if len(sites) < 2 or not names or len(set(names)) != dimension:
            raise ValueError(
                "at least two sites and unique parameter names are required"
            )
        if any(not isinstance(site, Site) for site in sites):
            raise TypeError("sites must be Site instances")
        if len({site.name for site in sites}) != len(sites):
            raise ValueError("site names must be unique")
        mean = np.asarray(self.mean_prior_mean, dtype=float)
        covariance = np.asarray(self.mean_prior_covariance, dtype=float)
        if mean.shape != (dimension,) or not np.all(np.isfinite(mean)):
            raise ValueError("mean_prior_mean has the wrong shape or values")
        if covariance.shape != (dimension, dimension):
            raise ValueError("mean_prior_covariance has the wrong shape")
        if not np.allclose(covariance, covariance.T, atol=1e-12):
            raise ValueError("mean_prior_covariance must be symmetric")
        mean_cholesky = np.linalg.cholesky(covariance)
        scale = np.asarray(self.huang_wand_scale, dtype=float)
        if scale.ndim == 0:
            scale = np.full(dimension, float(scale))
        if (
            scale.shape != (dimension,)
            or np.any(scale <= 0)
            or not np.all(np.isfinite(scale))
        ):
            raise ValueError("huang_wand_scale must be positive per coordinate")
        degrees = float(self.huang_wand_df)
        if not np.isfinite(degrees) or degrees <= 0:
            raise ValueError("huang_wand_df must be positive")
        object.__setattr__(self, "sites", sites)
        object.__setattr__(self, "parameter_names", names)
        object.__setattr__(self, "mean_prior_mean", frozen(mean))
        object.__setattr__(self, "mean_prior_covariance", frozen(covariance))
        object.__setattr__(self, "mean_prior_cholesky", frozen(mean_cholesky))
        object.__setattr__(self, "huang_wand_scale", frozen(scale))
        object.__setattr__(self, "huang_wand_df", degrees)
        iw_df = degrees + dimension - 1.0
        shape = 0.5 * (degrees + dimension)
        object.__setattr__(
            self,
            "_huang_wand_constant",
            float(
                0.5 * dimension * iw_df * np.log(degrees)
                - multigammaln(0.5 * iw_df, dimension)
                + np.sum(-np.log(scale) - gammaln(0.5) + gammaln(shape))
                - 0.5
                * (
                    dimension * np.log(2 * np.pi)
                    + 2 * np.log(np.diag(mean_cholesky)).sum()
                )
                + dimension * np.log(2.0)
            ),
        )
        object.__setattr__(
            self,
            "_partial_columns",
            frozen(
                np.concatenate([np.arange(row) for row in range(1, dimension)])
                if dimension > 1
                else np.empty(0)
            ),
        )
        object.__setattr__(self, "geometry", GaussianHierarchy(dimension))
        object.__setattr__(self, "prior", HuangWandPrior(self))

    @property
    def local_dimension(self) -> int:
        return len(self.parameter_names)

    @property
    def global_dimension(self) -> int:
        d = self.local_dimension
        return 2 * d + d * (d - 1) // 2


class GaussianHierarchy:
    """Pack and unpack ``theta = [mu, log(tau), partial-correlation eta]``."""

    def __init__(self, dimension: int):
        self.dimension = int(dimension)
        self.global_dimension = 2 * dimension + dimension * (dimension - 1) // 2

    def unpack(self, theta: Array) -> tuple[Array, Array, Array]:
        theta = np.asarray(theta, dtype=float)
        d = self.dimension
        if not np.all(np.isfinite(theta[d:])):
            raise FloatingPointError("global covariance coordinates are non-finite")
        cholesky = unpack_covariance(theta[d:], d)
        return theta[:d], np.exp(theta[d : 2 * d]), cholesky

    def pack(self, mean: Array, covariance: Array) -> Array:
        mean = np.asarray(mean, dtype=float)
        covariance = np.asarray(covariance, dtype=float)
        d = self.dimension
        scale = np.sqrt(np.diag(covariance))
        correlation = covariance / scale[:, None] / scale[None, :]
        correlation = 0.5 * (correlation + correlation.T)
        np.fill_diagonal(correlation, 1.0)
        cholesky = np.linalg.cholesky(correlation)
        eta: list[float] = []
        for row in range(1, d):
            remainder = 1.0
            for column in range(row):
                partial = np.clip(
                    cholesky[row, column] / remainder,
                    np.nextafter(-1.0, 0.0),
                    np.nextafter(1.0, 0.0),
                )
                eta.append(float(np.arctanh(partial)))
                remainder *= np.sqrt(1.0 - partial * partial)
        return np.concatenate((mean, np.log(scale), np.asarray(eta)))

    def pack_cholesky(self, mean: Array, cholesky: Array) -> Array:
        """Pack a covariance factor without forming its ill-conditioned Gram."""
        mean = np.asarray(mean, dtype=float)
        if not np.all(np.isfinite(mean)):
            raise ValueError("covariance factor is outside the packed coordinates")
        return np.concatenate((mean, pack_covariance(cholesky)))

    def covariance(self, theta: Array) -> Array:
        _, _, cholesky = self.unpack(theta)
        return cholesky @ cholesky.T

    def correlation(self, theta: Array) -> Array:
        _, scale, cholesky = self.unpack(theta)
        covariance = cholesky @ cholesky.T
        return covariance / scale[:, None] / scale[None, :]

    def sample(self, rng: np.random.Generator, theta: Array, size: int) -> Array:
        mean, _, cholesky = self.unpack(theta)
        return mean + rng.normal(size=(size, self.dimension)) @ cholesky.T

    def standardize(self, theta: Array, values: Array) -> Array:
        mean, _, cholesky = self.unpack(theta)
        return solve_triangular(
            cholesky,
            (np.asarray(values) - mean).T,
            lower=True,
            check_finite=False,
        ).T

    def from_standardized(self, theta: Array, values: Array) -> Array:
        mean, _, cholesky = self.unpack(theta)
        return mean + np.asarray(values) @ cholesky.T

    def natural_row(self, row: int) -> tuple[int, ...]:
        start = 2 * self.dimension + row * (row - 1) // 2
        return (row, self.dimension + row, *range(start, start + row))


class HuangWandPrior:
    """Marginal Huang--Wand density on the hierarchy coordinates."""

    def __init__(self, model: HuangWandModel):
        self.model = model
        self.geometry = model.geometry
        self.mean_cholesky = model.mean_prior_cholesky
        self.partial_columns = model._partial_columns
        self.constant = model._huang_wand_constant

    def sample(self, rng: np.random.Generator, size: int) -> Array:
        """Draw packed hierarchy rows from the normalized Huang--Wand prior.

        Sampling uses the defining auxiliary representation

        ``a_j ~ InvGamma(1/2, A_j^-2)`` and
        ``Sigma | a ~ InvWishart(nu + d - 1, 2 nu diag(a^-1))``.

        The auxiliaries are discarded after packing ``(mu, Sigma)`` into the
        marginal ``theta`` coordinates used by :meth:`logpdf`.
        """

        count = int(size)
        output = np.empty((count, self.model.global_dimension))
        d = self.model.local_dimension
        nu = self.model.huang_wand_df
        covariance_degrees = nu + d - 1.0
        auxiliary_gamma_scale = np.square(self.model.huang_wand_scale)
        for row in range(count):
            auxiliary = 1.0 / rng.gamma(
                shape=0.5,
                scale=auxiliary_gamma_scale,
            )
            covariance = np.asarray(
                invwishart.rvs(
                    df=covariance_degrees,
                    scale=np.diag(2.0 * nu / auxiliary),
                    random_state=rng,
                ),
                dtype=float,
            ).reshape(d, d)
            covariance = 0.5 * (covariance + covariance.T)
            mean = self.model.mean_prior_mean + self.mean_cholesky @ rng.normal(size=d)
            output[row] = self.geometry.pack(mean, covariance)
        return frozen(output)

    def logpdf(self, theta: Array) -> float:
        theta = np.asarray(theta, dtype=float)
        d = self.model.local_dimension
        mean, scale, cholesky = self.geometry.unpack(theta)
        correlation_cholesky = cholesky / scale[:, None]
        inverse_cholesky = solve_triangular(
            correlation_cholesky, np.eye(d), lower=True, check_finite=False
        )
        inverse_diagonal = np.diag(inverse_cholesky.T @ inverse_cholesky)
        eta = theta[2 * d :]
        log_one_minus = 2.0 * (np.log(2.0) - np.logaddexp(eta, -eta))
        log_determinant = 2.0 * np.log(scale).sum() + log_one_minus.sum()
        correlation_jacobian = 0.5 * np.sum((d - self.partial_columns) * log_one_minus)
        centered = solve_triangular(
            self.mean_cholesky,
            mean - self.model.mean_prior_mean,
            lower=True,
            check_finite=False,
        )
        nu = self.model.huang_wand_df
        integrated_shape = 0.5 * (nu + d)
        log_rate = np.logaddexp(
            np.log(nu) + np.log(inverse_diagonal) - 2.0 * np.log(scale),
            -2.0 * np.log(self.model.huang_wand_scale),
        )
        return float(
            self.constant
            - 0.5 * centered @ centered
            - 0.5 * (nu + 2.0 * d) * log_determinant
            - integrated_shape * log_rate.sum()
            + (d + 1.0) * np.log(scale).sum()
            + correlation_jacobian
        )
