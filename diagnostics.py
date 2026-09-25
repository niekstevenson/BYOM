"""Convergence diagnostics for generic hierarchy and local-cloud features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, rankdata

from .model import Array, HuangWandModel, frozen


def _split(values: Array) -> Array:
    chains = np.asarray(values, dtype=float)
    if chains.ndim == 2:
        chains = chains[:, :, None]
    if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[1] < 6:
        raise ValueError("diagnostic values need shape (chains, draws, features)")
    half = chains.shape[1] // 2
    return np.concatenate((chains[:, :half], chains[:, -half:]), axis=0)


def _rank_normalize(values: Array) -> Array:
    output = np.empty_like(values)
    total = values.shape[0] * values.shape[1]
    for column in range(values.shape[2]):
        ranks = rankdata(values[:, :, column].reshape(-1), method="average")
        probabilities = (ranks - 3.0 / 8.0) / (total + 1.0 / 4.0)
        output[:, :, column] = norm.ppf(probabilities).reshape(values.shape[:2])
    return output


def _rhat(values: Array) -> Array:
    draws = values.shape[1]
    within = np.mean(np.var(values, axis=1, ddof=1), axis=0)
    between = draws * np.var(np.mean(values, axis=1), axis=0, ddof=1)
    variance = (draws - 1.0) / draws * within + between / draws
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.sqrt(variance / within)
    means = np.mean(values, axis=1)
    globally_constant = (within == 0.0) & (np.ptp(means, axis=0) == 0.0)
    return np.where(globally_constant, 1.0, np.where(within > 0.0, result, np.inf))


def rank_rhat(values: Array) -> Array:
    split = _split(values)
    bulk = _rhat(_rank_normalize(split))
    folded = np.abs(split - np.median(split, axis=(0, 1))[None, None, :])
    return np.maximum(bulk, _rhat(_rank_normalize(folded)))


def bulk_ess(values: Array) -> Array:
    chains = _rank_normalize(_split(values))
    chain_count, draws, dimensions = chains.shape
    output = np.empty(dimensions)
    fft_size = 1 << (2 * draws - 1).bit_length()
    for column in range(dimensions):
        series = chains[:, :, column]
        centered = series - np.mean(series, axis=1, keepdims=True)
        within = float(np.mean(np.var(series, axis=1, ddof=1)))
        between = float(draws * np.var(np.mean(series, axis=1), ddof=1))
        variance = (draws - 1.0) / draws * within + between / draws
        if variance <= 0 or not np.isfinite(variance):
            output[column] = chain_count * draws if np.ptp(series) == 0.0 else 0.0
            continue
        transform = np.fft.rfft(centered, n=fft_size, axis=1)
        autocovariance = np.fft.irfft(
            transform * np.conjugate(transform), n=fft_size, axis=1
        )[:, :draws]
        mean_autocovariance = np.mean(autocovariance / draws, axis=0)
        correlations = 1.0 - (within - mean_autocovariance) / variance
        correlations[0] = 1.0
        pair_total, previous = 0.0, float("inf")
        for lag in range(0, draws - 1, 2):
            pair = float(correlations[lag] + correlations[lag + 1])
            if pair <= 0:
                break
            pair = min(pair, previous)
            pair_total += pair
            previous = pair
        integrated = max(1.0, -1.0 + 2.0 * pair_total)
        output[column] = min(chain_count * draws, chain_count * draws / integrated)
    return output


@dataclass(frozen=True, slots=True)
class FamilyDiagnostics:
    names: tuple[str, ...]
    rhat: Array
    ess: Array

    @property
    def max_rhat(self) -> float:
        return float(np.max(self.rhat))

    @property
    def min_ess(self) -> float:
        return float(np.min(self.ess))


@dataclass(frozen=True, slots=True)
class Diagnostics:
    families: dict[str, FamilyDiagnostics]
    converged: bool
    max_rhat: float
    min_ess: float


def _family(names: tuple[str, ...], values: Array) -> FamilyDiagnostics:
    return FamilyDiagnostics(names, frozen(rank_rhat(values)), frozen(bulk_ess(values)))


def feature_arrays(
    model: HuangWandModel,
    global_draws: Array,
    local_draws: Array,
    likelihood_draws: Array,
) -> dict[str, tuple[tuple[str, ...], Array]]:
    theta = np.asarray(global_draws, dtype=float)
    local = np.asarray(local_draws, dtype=float)
    likelihood = np.asarray(likelihood_draws, dtype=float)
    chains, draws, sites, dimension = local.shape
    if theta.shape != (chains, draws, model.global_dimension):
        raise ValueError("global and local draw shapes disagree")
    if likelihood.shape != (chains, draws, sites):
        raise ValueError("likelihood draw shape disagrees")
    geometry = model.geometry
    prior = model.prior

    lower_indices = np.tril_indices(dimension, -1)
    correlations = np.empty((chains, draws, lower_indices[0].size))
    variances = np.empty((chains, draws, dimension))
    covariances = np.empty((chains, draws, lower_indices[0].size))
    conditional_mean = np.empty((chains, draws, dimension))
    density = np.empty((chains, draws, 4))
    for chain in range(chains):
        for draw in range(draws):
            current_theta = theta[chain, draw]
            correlation = geometry.correlation(current_theta)
            correlations[chain, draw] = correlation[lower_indices]
            covariance = geometry.covariance(current_theta)
            variances[chain, draw] = np.diag(covariance)
            covariances[chain, draw] = covariance[lower_indices]
            system = covariance + sites * model.mean_prior_covariance
            conditional_mean[chain, draw] = model.mean_prior_mean + (
                model.mean_prior_covariance
                @ np.linalg.solve(
                    system,
                    local[chain, draw].sum(axis=0) - sites * model.mean_prior_mean,
                )
            )
            z = geometry.standardize(current_theta, local[chain, draw])
            _, _, cholesky = geometry.unpack(current_theta)
            gaussian = -0.5 * (
                sites
                * (
                    dimension * np.log(2 * np.pi)
                    + 2.0 * np.log(np.diag(cholesky)).sum()
                )
                + np.square(z).sum()
            )
            global_prior = prior.logpdf(current_theta)
            lower_likelihood = likelihood[chain, draw].sum()
            density[chain, draw] = (
                global_prior,
                gaussian,
                lower_likelihood,
                global_prior + gaussian + lower_likelihood,
            )

    local_mean = local.mean(axis=2)
    local_variance = np.var(local, axis=2, ddof=1)
    raw = [local_mean, np.log(local_variance)]
    raw_names = [*(f"local_mean:{name}" for name in model.parameter_names)]
    raw_names += [*(f"local_log_variance:{name}" for name in model.parameter_names)]
    if dimension > 1:
        centered = local - local_mean[:, :, None, :]
        covariance = np.einsum("ctsi,ctsj->ctij", centered, centered) / (sites - 1)
        standard = np.sqrt(np.diagonal(covariance, axis1=2, axis2=3))
        raw_correlation = covariance / standard[:, :, :, None] / standard[:, :, None, :]
        indices = np.tril_indices(dimension, -1)
        fisher = np.arctanh(
            np.clip(raw_correlation[:, :, indices[0], indices[1]], -0.999999, 0.999999)
        )
        raw.append(fisher)
        raw_names += [
            f"local_fisher_corr:{i},{j}" for i, j in zip(*indices, strict=True)
        ]

    eta_names = [f"partial_corr:{i},{j}" for i in range(1, dimension) for j in range(i)]
    native_names = (
        *(f"mu:{name}" for name in model.parameter_names),
        *(f"log_tau:{name}" for name in model.parameter_names),
        *eta_names,
    )
    reporting_names = (
        *(f"mu:{name}" for name in model.parameter_names),
        *(f"variance:{name}" for name in model.parameter_names),
        *(f"covariance:{i},{j}" for i in range(1, dimension) for j in range(i)),
        *(f"corr:{i},{j}" for i in range(1, dimension) for j in range(i)),
    )
    reporting = np.concatenate(
        (theta[:, :, :dimension], variances, covariances, correlations), axis=2
    )
    individual_names = tuple(
        f"{site.name}:{name}" for site in model.sites for name in model.parameter_names
    )
    return {
        "native": (tuple(native_names), theta),
        "reporting": (tuple(reporting_names), reporting),
        "raw": (tuple(raw_names), np.concatenate(raw, axis=2)),
        "conditional": (
            tuple(f"conditional_mu:{name}" for name in model.parameter_names),
            conditional_mean,
        ),
        "density": (
            ("global_prior", "gaussian_hierarchy", "lower_likelihood", "joint"),
            density,
        ),
        "individual": (
            individual_names,
            local.reshape(chains, draws, sites * dimension),
        ),
    }


def diagnose(
    model: HuangWandModel,
    global_draws: Array,
    local_draws: Array,
    likelihood_draws: Array,
    *,
    rhat_limit: float = 1.05,
    ess_target: float = 100.0,
) -> Diagnostics:
    families = {
        name: _family(names, values)
        for name, (names, values) in feature_arrays(
            model, global_draws, local_draws, likelihood_draws
        ).items()
    }
    maximum = max(family.max_rhat for family in families.values())
    minimum = min(family.min_ess for family in families.values())
    return Diagnostics(
        families,
        bool(maximum < rhat_limit and minimum > ess_target),
        maximum,
        minimum,
    )
