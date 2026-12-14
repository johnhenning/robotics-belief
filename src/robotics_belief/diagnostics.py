"""Offline Gaussian consistency checks and fixed-interval smoothing."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from .gaussian import Array, Gaussian, _array, _stamp, _wrap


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


def rts_smooth(
    filtered: Sequence[Gaussian],
    predicted: Sequence[Gaussian],
    transitions: Sequence[ArrayLike],
) -> tuple[Gaussian, ...]:
    """Rauch–Tung–Striebel backward pass for linear states with independent process noise."""
    if not filtered or len(filtered) != len(predicted) + 1 or len(predicted) != len(transitions):
        raise ValueError("Require one prediction and transition for every interval")
    result = list(filtered)
    for k in reversed(range(len(predicted))):
        state, prior, future = filtered[k], predicted[k], result[k + 1]
        f = _array(transitions[k])
        if (
            not state.stamp_ns < prior.stamp_ns == future.stamp_ns
            or not state.frame == prior.frame == future.frame
            or not state.mean.shape == prior.mean.shape == future.mean.shape
            or f.shape != state.cov.shape
        ):
            raise ValueError("Mismatched interval time, frame or dimension")
        factor = _factor(prior.cov)
        cross = state.cov @ f.T
        gain = np.linalg.solve(factor.T, np.linalg.solve(factor, cross.T)).T
        mean = state.mean + gain @ (future.mean - prior.mean)

        # Recover Q and reject impossible priors, tolerating roundoff from
        # subtracting the propagated covariance. Use a Joseph-form update
        # to avoid subtracting nearly equal matrices again in the smoother.
        q = prior.cov - f @ cross
        values, basis = np.linalg.eigh(0.5 * (q + q.T))
        tol = 64 * np.finfo(float).eps * len(q) * np.max(np.abs(prior.cov))
        if values[0] < -tol:
            raise ValueError("Prediction implies negative process variance")
        noise = (basis * np.maximum(values, 0.0)) @ basis.T
        residual = np.eye(len(q)) - gain @ f
        cov = residual @ state.cov @ residual.T + gain @ (noise + future.cov) @ gain.T
        result[k] = Gaussian(mean, (cov + cov.T) * 0.5, state.stamp_ns, state.frame)
    return tuple(result)
