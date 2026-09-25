"""Batched generalized elliptical slice sampling with a held Student reference."""

from collections.abc import Callable
from numbers import Integral

import numpy as np

from .model import Array, frozen
from .student import StudentTComponent


def gess_update(
    values: Array,
    cached_target: Array,
    rngs: tuple[np.random.Generator, ...],
    references: tuple[StudentTComponent, ...],
    log_target: Callable[[Array, np.ndarray], Array],
    *,
    maximum_steps: int = 1_000,
) -> tuple[Array, Array, Array]:
    """One reversible GESS update with a frozen reference and target per chain.

    ``log_target(rows, chain_indices)`` evaluates the complete log target for
    the indicated chains. The reference can depend on the held complement of
    a conditional update, but must remain fixed throughout this call. Only
    unresolved chains enter each bracket callback. A bracket cap raises; it
    never returns an unverified endpoint.
    """

    current = np.asarray(values, dtype=float)
    cached = np.asarray(cached_target, dtype=float)
    if current.ndim != 2 or not np.all(np.isfinite(current)):
        raise ValueError("GESS values must be a finite chain-by-coordinate array")
    chains, dimension = current.shape
    if (
        chains < 1
        or dimension < 1
        or cached.shape != (chains,)
        or np.any(np.isnan(cached))
        or np.any(np.isposinf(cached))
        or len(rngs) != chains
        or len(references) != chains
        or any(
            not isinstance(reference, StudentTComponent)
            or reference.dimension != dimension
            for reference in references
        )
    ):
        raise ValueError("GESS targets, references, and chain dimensions disagree")
    if (
        not isinstance(maximum_steps, Integral)
        or isinstance(maximum_steps, (bool, np.bool_))
        or maximum_steps < 1
    ):
        raise ValueError("maximum_steps must be a positive integer")

    def reference_logs(rows: Array, indices: np.ndarray) -> Array:
        reference = references[int(indices[0])]
        if all(references[int(index)] is reference for index in indices):
            return reference.logpdf(rows)
        return np.array(
            [
                references[int(index)].logpdf(row)[0]
                for row, index in zip(rows, indices, strict=True)
            ]
        )

    output = current.copy()
    output_target = cached.copy()
    means = np.stack([reference.mean for reference in references])
    centered = current - means
    directions = np.empty_like(current)
    threshold = cached - reference_logs(current, np.arange(chains))
    angles = np.empty(chains)
    lower = np.empty(chains)
    upper = np.empty(chains)
    for chain, rng in enumerate(rngs):
        _, conditional_cholesky = references[chain].conditional_gaussian(
            rng, current[chain]
        )
        directions[chain] = conditional_cholesky @ rng.normal(size=dimension)
        threshold[chain] -= rng.exponential()
        angles[chain] = rng.uniform(0.0, 2.0 * np.pi)
        lower[chain] = angles[chain] - 2.0 * np.pi
        upper[chain] = angles[chain]

    steps = np.zeros(chains, dtype=np.int64)
    pending = np.arange(chains)
    while pending.size:
        steps[pending] += 1
        if int(np.max(steps)) > maximum_steps:
            raise RuntimeError("GESS bracket failed to close")
        # The displacement form returns the incumbent exactly at angle zero.
        candidate = (
            current[pending]
            - 2.0
            * centered[pending]
            * np.square(np.sin(0.5 * angles[pending]))[:, None]
            + directions[pending] * np.sin(angles[pending])[:, None]
        )
        candidate_target = np.asarray(log_target(candidate, pending), dtype=float)
        if (
            candidate_target.shape != (pending.size,)
            or np.any(np.isnan(candidate_target))
            or np.any(np.isposinf(candidate_target))
        ):
            raise ValueError(
                "GESS log target must return one finite or -inf value per row"
            )
        residual = candidate_target - reference_logs(candidate, pending)
        accepted_mask = residual > threshold[pending]
        accepted = pending[accepted_mask]
        if accepted.size:
            output[accepted] = candidate[accepted_mask]
            output_target[accepted] = candidate_target[accepted_mask]
        rejected = pending[~accepted_mask]
        for chain in rejected:
            angle = angles[chain]
            if angle < 0.0:
                lower[chain] = angle
            else:
                upper[chain] = angle
            angles[chain] = rngs[chain].uniform(lower[chain], upper[chain])
        pending = rejected

    steps.setflags(write=False)
    return frozen(output), frozen(output_target), steps
