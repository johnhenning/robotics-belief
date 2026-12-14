"""Offline fixed-interval smoothing with independent additive process noise."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ._kalman import _gain, _joseph
from ._validation import _array
from .gaussian import Gaussian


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
        cross = state.cov @ f.T
        gain = _gain(cross, prior.cov, "Need positive definite covariance")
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
        cov = _joseph(state.cov, f, gain, noise + future.cov)
        result[k] = Gaussian(mean, (cov + cov.T) * 0.5, state.stamp_ns, state.frame)
    return tuple(result)
