"""Shared Gaussian correction and backward smoothing kernels."""

import numpy as np

from ._validation import Array


def _gain(cross: Array, covariance: Array, error: str) -> Array:
    """Solve K S = cross for positive definite S without forming an inverse."""
    try:
        factor = np.linalg.cholesky(covariance)
        return np.linalg.solve(factor.T, np.linalg.solve(factor, cross.T)).T
    except np.linalg.LinAlgError as exc:
        raise ValueError(error) from exc


def _joseph(prior: Array, matrix: Array, gain: Array, noise: Array) -> Array:
    """Keep both covariance contributions explicit to avoid subtractive cancellation."""
    residual = np.eye(len(prior)) - gain @ matrix
    return residual @ prior @ residual.T + gain @ noise @ gain.T
