"""Compare raw observations, causal filtering and offline smoothing in planar motion."""

from functools import partial
from math import log
from typing import Any

import numpy as np
from robolab_methods import Method, serve

from . import Gaussian, nees, predict_velocity, rts_smooth

_DT = 0.1
_INITIAL = np.array([0.0, 0.0, 1.0, 0.5])
_ACCEL = 0.8


def _estimate(observations: list[Gaussian], method: str) -> list[Gaussian]:
    if method == "raw":
        return observations
    h = np.eye(2, 4)
    initial = Gaussian(_INITIAL, np.eye(4) * 0.25, 0)
    filtered = [initial.condition(observations[0], h)]
    predicted = []
    for observation in observations[1:]:
        prior = predict_velocity(filtered[-1], observation.stamp_ns, _ACCEL)
        predicted.append(prior)
        filtered.append(prior.condition(observation, h))
    if method == "rts":
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2) * _DT
        states = rts_smooth(filtered, predicted, [transition] * len(predicted))
    else:
        states = filtered
    return [Gaussian(s.mean[:2], s.cov[:2, :2], s.stamp_ns) for s in states]


def _run(seed: int, config: dict[str, Any], *, method: str) -> dict[str, Any]:
    if config.keys() - {"samples", "noise_mm"}:
        raise ValueError("Expected only samples and noise_mm")
    count = config.get("samples", 120)
    noise = config.get("noise_mm", 200)
    if type(count) is not int or not 3 <= count <= 2000:
        raise ValueError("samples must be an integer in [3, 2000]")
    if type(noise) is not int or not 1 <= noise <= 10000:
        raise ValueError("noise_mm must be an integer in [1, 10000]")
    sigma = noise / 1000
    rng = np.random.default_rng(seed)
    state = _INITIAL + rng.normal(0, 0.5, 4)
    truth = np.empty((count, 2))
    truth[0] = state[:2]
    for i, accel in enumerate(rng.normal(0, _ACCEL, (count - 1, 2)), start=1):
        state[:2] += _DT * state[2:] + 0.5 * _DT**2 * accel
        state[2:] += _DT * accel
        truth[i] = state[:2]
    observed = truth + rng.normal(0, sigma, truth.shape)
    covariance = np.eye(2) * sigma**2
    measurements = [Gaussian(z, covariance, i * 100_000_000) for i, z in enumerate(observed)]
    estimates = _estimate(measurements, method)

    errors = np.linalg.norm(np.stack([s.mean for s in estimates]) - truth, axis=1)
    consistency = np.array(
        [
            nees(s, xy, stamp_ns=m.stamp_ns, frame="world")
            for s, xy, m in zip(estimates, truth, measurements, strict=True)
        ]
    )
    return {
        "uses_future_samples": method == "rts",
        "last_xy_m": estimates[-1].mean.tolist(),
        "metrics": {
            "samples": count,
            "xy_rmse_m": float(np.sqrt(np.mean(errors**2))),
            "p95_error_m": float(np.percentile(errors, 95)),
            "mean_xy_nees": float(consistency.mean()),
            "coverage_95": float(np.mean(consistency <= -2 * log(0.05))),
        },
    }


def methods() -> list[Method]:
    return [
        Method("raw", "Direct position observations", partial(_run, method="raw")),
        Method("kalman", "Causal constant-velocity Kalman filter", partial(_run, method="kalman")),
        Method("rts", "Offline Rauch–Tung–Striebel smoother", partial(_run, method="rts")),
    ]


def main() -> None:
    serve("robotics-belief", methods())
