from math import pi

import numpy as np
import pytest
from numpy.testing import assert_allclose

from robotics_belief import Gaussian, predict_velocity, project_point


def test_predict_and_update_without_mutating_inputs() -> None:
    mean = np.array([1.0])
    cov = np.array([[3.0]])
    start = Gaussian(mean, cov, 40, "odom")
    mean[:] = 9
    cov[:] = 9
    predicted = start.predict([2], [[1]], 45)
    posterior = predicted.update(Gaussian([8], [[1]], 45, "odom"))
    assert_allclose(start.mean, [1])
    assert_allclose(start.cov, [[3]])
    assert_allclose(predicted.mean, [3])
    assert_allclose(predicted.cov, [[4]])
    assert_allclose(posterior.mean, [7])
    assert_allclose(posterior.cov, [[0.8]])
    assert posterior.stamp_ns == 45 and posterior.frame == "odom"
    with pytest.raises(ValueError):
        posterior.cov[0, 0] = 4
    with pytest.raises(ValueError):
        posterior.mean.setflags(write=True)


def test_full_covariance_against_information_form() -> None:
    a = Gaussian([1.0, 4.0], [[4, 1], [1, 2]], 22)
    b = Gaussian([5.0, 0.0], [[2, -1], [-1, 1]], 22)
    for belief, w, v in [(a.update(b), 1.0, 1.0), (a.intersect(b, 0.25), 0.25, 0.75)]:
        pa = w * np.linalg.inv(a.cov)
        pb = v * np.linalg.inv(b.cov)
        cov = np.linalg.inv(pa + pb)
        assert_allclose(belief.mean, cov @ (pa @ a.mean + pb @ b.mean))
        assert_allclose(belief.cov, cov)
        assert_allclose(belief.cov, belief.cov.T)


def test_intersection_avoids_false_information_from_duplicate() -> None:
    same = Gaussian([1, 2], [[1, 0.1], [0.1, 2]], 33)
    assert_allclose(same.update(same).cov, same.cov / 2)
    assert_allclose(same.intersect(same, 0.3).cov, same.cov)
    for bad_weight in (0, 1, -0.1, float("nan")):
        with pytest.raises(ValueError):
            same.intersect(same, bad_weight)


def test_yaw_innovation_uses_short_arc_and_propagates_cross_terms() -> None:
    a = Gaussian([0, 0, pi - 0.1], [[1, 0, 0.5], [0, 1, 0], [0.5, 0, 1]], 0)
    b = Gaussian([0, 0, -pi + 0.2], np.eye(3), 0)
    fused = a.update(b, yaw_index=2)
    assert fused.mean[0] == pytest.approx(0.04)
    assert fused.mean[2] == pytest.approx(-pi + 0.04)
    assert a.intersect(b, 0.5, yaw_index=2).mean[2] == pytest.approx(-pi + 0.04)
    assert a.predict([0, 0, 0.2], np.eye(3), 1, yaw_index=2).mean[2] == pytest.approx(-pi + 0.1)
    with pytest.raises(ValueError):
        a.update(b, yaw_index=3)


def test_rank_deficient_individual_covariances() -> None:
    a = Gaussian([1, 1], np.diag([0, 1]), 1)
    b = Gaussian([2, 2], np.diag([1, 0]), 1)
    fused = a.update(b)
    assert_allclose(fused.mean, [1, 2])
    assert_allclose(fused.cov, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="Singular"):
        a.update(a)


def test_invalid_states_and_mismatches() -> None:
    for mean in ([], [np.nan], [np.inf], [2j], [[1, 2]]):
        with pytest.raises(ValueError):
            Gaussian(mean, [[1]], 0)
    for cov in (np.eye(3), [[1, 0], [1, 1]], [[1, 2], [2, 1]], [[np.inf, 0], [0, 1]]):
        with pytest.raises(ValueError):
            Gaussian([1, 2], cov, 0)
    for stamp in (-1, 2**63, True):
        with pytest.raises(ValueError):
            Gaussian([1], [[1]], stamp)
    with pytest.raises(ValueError):
        Gaussian([1], [[1]], 0, " ")
    state = Gaussian([1], [[1]], 1)
    for other in [
        Gaussian([1], [[1]], 0),
        Gaussian([1], [[1]], 1, "map"),
        Gaussian([1, 2], np.eye(2), 1),
    ]:
        with pytest.raises(ValueError):
            state.update(other)
    for stamp in (0, 1):
        with pytest.raises(ValueError):
            state.predict([0], [[1]], stamp)
    with pytest.raises(ValueError):
        state.predict([0, 0], [[1]], 2)
    with pytest.raises(ValueError):
        state.predict([0], [[-0.01]], 2)


def test_projection_rotates_anisotropic_noise_and_adds_yaw_uncertainty() -> None:
    pose = Gaussian([4, 5, pi / 2], np.diag([0.0, 0.0, 0.01**2]), 1, "map")
    point = project_point(pose, [10, 0], np.diag([0.04, 0.09]))
    assert_allclose(point.mean, [4, 15])
    assert_allclose(point.cov, np.diag([0.09 + 0.1**2, 0.04]), atol=1e-12)
    assert point.stamp_ns == 1 and point.frame == "map"
    with pytest.raises(ValueError):
        project_point(pose, [1, 0, 1], np.eye(2))
    with pytest.raises(ValueError):
        project_point(point, [1, 0], np.eye(2))
    with pytest.raises(ValueError):
        project_point(pose, [1, 0], np.eye(3))


def test_projected_covariance_matches_sampled_small_rotations() -> None:
    rng = np.random.default_rng(39)
    factor = np.array([[0.04, 0, 0], [0.02, 0.03, 0], [0.005, -0.004, 0.01]])
    pose = Gaussian([2, -1, 0.4], factor @ factor.T, 3)
    sensor_cov = np.array([[0.001, 0.0002], [0.0002, 0.004]])
    point = project_point(pose, [4, -2], sensor_cov)
    n = 100_000
    x, y, yaw = rng.multivariate_normal(pose.mean, pose.cov, n).T
    u, v = rng.multivariate_normal([4, -2], sensor_cov, n).T
    world = np.array([x + u * np.cos(yaw) - v * np.sin(yaw), y + u * np.sin(yaw) + v * np.cos(yaw)])
    relative_error = np.linalg.norm(point.cov - np.cov(world)) / np.linalg.norm(point.cov)
    print(f"Projected covariance relative Frobenius error = {relative_error:.6f}")
    assert relative_error < 0.02
    assert_allclose(world.mean(axis=1), point.mean, atol=0.001)


def test_velocity_position_cross_covariance_and_step_noise() -> None:
    state = Gaussian([1, -3, 2, 1], np.diag([0, 0, 1, 2]), 99, "map")
    after = predict_velocity(state, 2_000_000_099, 0.5)
    assert_allclose(after.mean, [5, -1, 2, 1])
    assert_allclose(after.cov, [[5, 0, 3, 0], [0, 9, 0, 5], [3, 0, 2, 0], [0, 5, 0, 3]])
    assert after.frame == state.frame and after.stamp_ns == 2_000_000_099
    for sigma in (-1.0, np.nan):
        with pytest.raises(ValueError):
            predict_velocity(state, 100, sigma)
    with pytest.raises(ValueError):
        predict_velocity(state, 99, 0)
    with pytest.raises(ValueError):
        predict_velocity(Gaussian([0, 0], np.eye(2), 99), 100, 0)


def test_position_measurement_updates_correlated_velocity() -> None:
    initial = Gaussian([0, 0, 1, 2], np.diag([0, 0, 1, 1]), 0)
    predicted = predict_velocity(initial, 1_000_000_000, 0)
    position = Gaussian([3, 0], np.eye(2), predicted.stamp_ns)
    posterior = predicted.condition(position, [[1, 0, 0, 0], [0, 1, 0, 0]])
    assert_allclose(posterior.mean, [2, 1, 2, 1])
    assert_allclose(posterior.cov, predicted.cov * 0.5)
    with pytest.raises(ValueError):
        predicted.condition(position, np.eye(4))
    with pytest.raises(ValueError):
        predicted.condition(position, [[1, 0, 0, 0], [0, np.nan, 0, 0]])
    with pytest.raises(ValueError):
        predicted.update(position)
