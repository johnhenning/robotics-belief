"""Gaussian consistency checks and linear observability."""

import numpy as np
from numpy.typing import ArrayLike

from ._validation import Array, _array, _stamp, _wrap
from .gaussian import Gaussian
from .smoothing import rts_smooth as rts_smooth  # Preserve the original import path.


def _factor(covariance: Array) -> Array:
    try:
        return np.linalg.cholesky(_array(covariance))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Need positive definite covariance") from exc


def _score(residual: Array, covariance: Array, yaw_index: int | None) -> float:
    error = np.linalg.solve(_factor(covariance), _wrap(residual, yaw_index))
    return float(error @ error)


def nees(
    estimate: Gaussian, truth: ArrayLike, *, stamp_ns: int, frame: str, yaw_index: int | None = None
) -> float:
    """Normalized estimation error squared against a synchronized exact reference."""
    _stamp(stamp_ns)
    reference = _array(truth)
    if (
        frame != estimate.frame
        or stamp_ns != estimate.stamp_ns
        or reference.shape != estimate.mean.shape
    ):
        raise ValueError("Mismatched reference time, frame or dimension")
    return _score(estimate.mean - reference, estimate.cov, yaw_index)


def nis(
    prior: Gaussian,
    observation: Gaussian,
    matrix: ArrayLike | None = None,
    *,
    yaw_index: int | None = None,
) -> float:
    """Normalized innovation squared before an independent linear measurement update."""
    if prior.stamp_ns != observation.stamp_ns or prior.frame != observation.frame:
        raise ValueError("Mismatched observation time or frame")
    h = np.eye(len(prior.mean)) if matrix is None else _array(matrix)
    if h.shape != (len(observation.mean), len(prior.mean)):
        raise ValueError("Measurement dimension mismatch")
    return _score(
        observation.mean - h @ prior.mean,
        h @ prior.cov @ h.T + observation.cov,
        yaw_index,
    )


def observability_rank(transition: ArrayLike, measurement: ArrayLike) -> int:
    """Numerical rank of the discrete LTI observability matrix over n steps."""
    f, h = _array(transition), _array(measurement)
    if f.ndim != 2 or not f.size or f.shape[0] != f.shape[1]:
        raise ValueError("Expected a square state transition")
    if h.ndim != 2 or not h.size or h.shape[1] != len(f):
        raise ValueError("Measurement dimension mismatch")
    blocks = [h]
    for _ in range(len(f) - 1):
        blocks.append(_array(blocks[-1] @ f))
    return int(np.linalg.matrix_rank(np.vstack(blocks)))
