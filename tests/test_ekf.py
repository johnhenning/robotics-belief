from math import atan2, cos, hypot, pi, sin

import numpy as np
import pytest
from numpy.testing import assert_allclose

from robotics_belief import Gaussian, ekf_predict, ekf_update
from robotics_belief.gaussian import Array


def test_linear_equivalence() -> None:
    a = Gaussian([1, 2, 0.3], [[2, 1, 0.2], [1, 3, 0], [0.2, 0, 1]], 4, "map")
    u = np.array([1, 2, 3])
    q = np.eye(3) * 0.1
    b = ekf_predict(a, lambda x: (x + u, np.eye(3)), q, 7, yaw_index=2)
    expected = a.predict(u, q, 7, yaw_index=2)
    assert_allclose(b.mean, expected.mean)
    assert_allclose(b.cov, expected.cov)
    z = Gaussian([2.1, 4.3], np.diag([0.1, 0.2]), 7, "map")
    h = np.array([[1, 0.5, 0], [0, 1, 0]])
    posterior = ekf_update(b, z, lambda x: (h @ x, h))
    linear = expected.condition(z, h)
    assert_allclose(posterior.mean, linear.mean)
    assert_allclose(posterior.cov, linear.cov)
    assert posterior.frame == "map" and posterior.stamp_ns == 7


def test_bearing_and_yaw_use_different_indices() -> None:
    a = Gaussian([0, 0, pi - 0.02], np.eye(3), 1)
    z = Gaussian([1, -pi + 0.08], np.eye(2), 1)
    corrected = ekf_update(
        a, z, lambda x: ([1, x[2]], [[0, 0, 0], [0, 0, 1]]), yaw_index=2, bearing_index=1
    )
    assert_allclose(corrected.mean, [0, 0, -pi + 0.03])
    assert_allclose(corrected.cov, np.diag([1, 1, 0.5]))


def _odometry(x: Array) -> tuple[Array, Array]:
    dx, dy = 0.1 * cos(x[2]), 0.1 * sin(x[2])
    return x + [dx, dy, 0.03], np.array([[1, 0, -dy], [0, 1, dx], [0, 0, 1]])


def _landmark(x: Array) -> tuple[Array, Array]:
    dx, dy = 4.0 - x[0], -1.0 - x[1]
    d = hypot(dx, dy)
    z = np.array([d, atan2(dy, dx) - x[2]])
    return z, np.array([[-dx / d, -dy / d, 0], [dy / d**2, -dx / d**2, -1]])


def test_toy_odometry_with_range_bearing() -> None:
    rng = np.random.default_rng(41)
    reference = np.array([0.0, 0.0, 2.9])
    state = Gaussian(reference, np.eye(3) * 0.001, 0)
    open_loop = state
    sigma = np.array([0.01, 0.01, 0.01])
    obs_sigma = np.array([0.02, 0.01])
    q = np.diag(sigma**2)
    errors, drift = [], []
    for i in range(1, 101):
        stamp = i * 100_000_000
        reference = _odometry(reference)[0] + rng.normal(size=3) * sigma
        z = _landmark(reference)[0] + rng.normal(size=2) * obs_sigma
        z[1] = (z[1] + pi) % (2 * pi) - pi
        measurement = Gaussian(z, np.diag(obs_sigma**2), stamp)
        prior = ekf_predict(state, _odometry, q, stamp, yaw_index=2)
        open_loop = ekf_predict(open_loop, _odometry, q, stamp, yaw_index=2)
        state = ekf_update(prior, measurement, _landmark, yaw_index=2, bearing_index=1)
        assert -pi <= state.mean[2] < pi
        assert np.linalg.eigvalsh(state.cov).min() > 0
        errors.append(np.linalg.norm(state.mean[:2] - reference[:2]))
        drift.append(np.linalg.norm(open_loop.mean[:2] - reference[:2]))
    corrected = np.sqrt(np.mean(np.square(errors)))
    baseline = np.sqrt(np.mean(np.square(drift)))
    print(f"Planar RMSE (m) EKF={corrected:.6f} odometry={baseline:.6f}")
    assert corrected < baseline


def test_reject_invalid_inputs() -> None:
    a = Gaussian([0], [[0]], 1)
    with pytest.raises(ValueError, match="advance"):
        ekf_predict(a, lambda x: (x, [[1]]), [[1]], 1)
    with pytest.raises(ValueError, match="dimension"):
        ekf_predict(a, lambda x: (x, [[1, 2]]), [[1]], 2)
    with pytest.raises(ValueError, match="dimension"):
        ekf_update(a, a, lambda x: ([0, 0], [[1]]))
    with pytest.raises(ValueError, match="dimension"):
        ekf_update(a, a, lambda x: (x, [[1], [2]]))
    with pytest.raises(ValueError, match="finite"):
        ekf_update(a, a, lambda x: (x, [[np.nan]]))
    with pytest.raises(ValueError, match="Singular"):
        ekf_update(a, a, lambda x: (x, [[1]]))
    with pytest.raises(ValueError, match="index"):
        ekf_update(a, a, lambda x: (x, [[1]]), bearing_index=1)
    for z in [Gaussian([0], [[1]], 2), Gaussian([0], [[1]], 1, "map")]:
        with pytest.raises(ValueError, match="timestamp"):
            ekf_update(a, z, lambda x: (x, [[1]]))


def test_scalar_nonlinear_innovation_is_z_minus_h_of_x() -> None:
    def square(x: Array) -> tuple[Array, Array]:
        return x**2, np.diag(2 * x)

    a = Gaussian([1], [[0.25]], 0)
    prior = ekf_predict(a, square, [[0.1]], 1)
    assert_allclose(prior.cov, [[1.1]])
    corrected = ekf_update(prior, Gaussian([2], [[0.6]], 1), square)
    assert_allclose(corrected.mean, [1.44])
    assert_allclose(corrected.cov, [[0.132]])


def test_toy_jacobians_against_finite_differences() -> None:
    x = np.array([0.3, 0.8, 1.6])
    for model in (_odometry, _landmark):
        _, jac = model(x)
        for i, step in enumerate(np.eye(3) * 1e-6):
            derivative = (model(x + step)[0] - model(x - step)[0]) / 2e-6
            assert_allclose(jac[:, i], derivative, atol=1e-8)
