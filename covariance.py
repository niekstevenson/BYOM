"""Shared packed-covariance geometry and stable inverse-Wishart draws."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

Array = np.ndarray


def unpack_covariance(parameters: Array, dimension: int) -> Array:
    """Decode [log tau, partial eta], preserving arbitrary leading draw axes."""
    values = np.asarray(parameters, dtype=float)
    size = dimension + dimension * (dimension - 1) // 2
    if values.ndim < 1 or values.shape[-1] != size or not np.all(np.isfinite(values)):
        raise ValueError("packed covariance parameters have the wrong shape or values")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scale = np.exp(values[..., :dimension])
        partial = np.tanh(values[..., dimension:])
    if np.any(scale <= 0.0) or not np.all(np.isfinite(scale)):
        raise FloatingPointError("covariance scale overflow or underflow")
    correlation = np.zeros((*values.shape[:-1], dimension, dimension))
    correlation[..., 0, 0] = 1.0
    position = 0
    for row in range(1, dimension):
        log_remainder = 0.0 if values.ndim == 1 else np.zeros(values.shape[:-1])
        for column in range(row):
            correlation[..., row, column] = (
                np.exp(log_remainder) * partial[..., position]
            )
            eta = values[..., dimension + position]
            log_remainder += np.log(2.0) - np.logaddexp(eta, -eta)
            position += 1
        correlation[..., row, row] = np.exp(log_remainder)
    cholesky = scale[..., :, None] * correlation
    if not np.all(np.isfinite(cholesky)) or np.any(
        np.diagonal(cholesky, axis1=-2, axis2=-1) <= 0.0
    ):
        raise FloatingPointError("packed covariance is numerically singular")
    return cholesky


def pack_covariance(cholesky: Array) -> Array:
    """Pack a lower covariance factor without forming its Gram matrix."""
    factor = np.asarray(cholesky, dtype=float)
    if (
        factor.ndim != 2
        or factor.shape[0] != factor.shape[1]
        or not np.all(np.isfinite(factor))
        or np.any(np.diag(factor) <= 0.0)
        or np.any(np.triu(factor, 1) != 0.0)
    ):
        raise ValueError("covariance factor is invalid")
    dimension = factor.shape[0]
    scale = np.hypot.reduce(factor, axis=1)
    eta: list[float] = []
    for row in range(1, dimension):
        for column in range(row):
            tail = np.hypot.reduce(factor[row, column + 1 : row + 1])
            eta.append(float(np.arcsinh(factor[row, column] / tail)))
    packed = np.concatenate((np.log(scale), np.asarray(eta, dtype=float)))
    if not np.all(np.isfinite(packed)):
        raise ValueError("covariance factor is outside the packed coordinates")
    return packed


def inverse_wishart_factor_from_gram_rows(
    rng: np.random.Generator,
    degrees: float,
    gram_rows: Array,
) -> Array:
    """Draw an inverse-Wishart Cholesky factor from a factor of its scale.

    Reduced QR obtains the scale factor without forming ``rows.T @ rows``.
    The lower-triangular Bartlett draw then produces a direct square root of
    the inverse-Wishart sample, avoiding a second ill-conditioned Gram matrix.
    """

    rows = np.asarray(gram_rows, dtype=float)
    if (
        rows.ndim != 2
        or rows.shape[0] < rows.shape[1]
        or rows.shape[1] == 0
        or not np.all(np.isfinite(rows))
    ):
        raise np.linalg.LinAlgError("inverse-Wishart Gram factor is invalid")
    dimension = rows.shape[1]
    if not np.isfinite(degrees) or degrees <= dimension - 1.0:
        raise np.linalg.LinAlgError("inverse-Wishart degrees are invalid")
    magnitude = float(np.max(np.abs(rows)))
    if not np.isfinite(magnitude) or magnitude <= 0.0:
        raise np.linalg.LinAlgError("inverse-Wishart Gram factor has no scale")

    _, upper = np.linalg.qr(rows / magnitude, mode="reduced")
    diagonal = np.diag(upper)
    if not np.all(np.isfinite(upper)) or np.any(diagonal == 0.0):
        raise np.linalg.LinAlgError(
            "inverse-Wishart Gram factor is numerically rank deficient"
        )
    signs = np.where(diagonal < 0.0, -1.0, 1.0)
    upper = signs[:, None] * upper

    bartlett = np.zeros((dimension, dimension))
    triangle = np.tril_indices(dimension, k=-1)
    bartlett[triangle] = rng.normal(size=triangle[0].size)
    indices = np.arange(dimension)
    chi_degrees = degrees - dimension + 1.0 + indices
    bartlett[indices, indices] = np.sqrt(rng.chisquare(chi_degrees))
    if not np.all(np.isfinite(bartlett)) or np.any(np.diag(bartlett) <= 0.0):
        raise np.linalg.LinAlgError("inverse-Wishart Bartlett draw is invalid")

    normalized = solve_triangular(
        bartlett.T,
        upper,
        lower=False,
        check_finite=False,
    ).T
    with np.errstate(over="ignore", invalid="ignore"):
        factor = magnitude * normalized
    if (
        factor.shape != (dimension, dimension)
        or not np.all(np.isfinite(factor))
        or np.any(np.diag(factor) <= 0.0)
        or np.any(np.triu(factor, 1) != 0.0)
    ):
        raise np.linalg.LinAlgError("inverse-Wishart draw factor is invalid")
    return factor
