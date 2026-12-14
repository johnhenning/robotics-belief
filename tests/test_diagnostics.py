from math import pi

import numpy as np
import pytest
from numpy.testing import assert_allclose

from robotics_belief import Gaussian, nees, nis, observability_rank, rts_smooth


def test_consistency_with_full_covariance_and_short_arc() -> None:
    prior = Gaussian([1, 2], [[2, 1], [1, 2]], 7)
    assert nees(prior, [0, 1], stamp_ns=7, frame="world") == pytest.approx(2 / 3)
    assert nis(prior, Gaussian([5], [[2]], 7), [[1, 1]]) == pytest.approx(0.5)
    pose = Gaussian([pi - 0.1], [[0.5]], 7)
    fix = Gaussian([-pi + 0.1], [[0.5]], 7)
    assert nis(pose, fix, yaw_index=0) == pytest.approx(0.04)
    assert nees(pose, fix.mean, stamp_ns=7, frame="world", yaw_index=0) == pytest.approx(0.08)


def test_diagnostics_require_aligned_inputs() -> None:
    prior = Gaussian([1], [[0]], 7)
    for t, frame in [(6, "world"), (7, "map")]:
        with pytest.raises(ValueError, match="Mismatched"):
            nees(prior, [0], stamp_ns=t, frame=frame)
        with pytest.raises(ValueError, match="Mismatched"):
            nis(prior, Gaussian([1], [[1]], t, frame))
    with pytest.raises(ValueError, match="positive definite"):
        nis(prior, prior)
    with pytest.raises(ValueError, match="positive definite"):
        nees(prior, [0], stamp_ns=7, frame="world")
    with pytest.raises(ValueError, match="dimension"):
        nis(prior, prior, np.eye(2))


def test_constant_velocity_observability() -> None:
    assert observability_rank([[1, 0.1], [0, 1]], [[1, 0]]) == 2
    assert observability_rank(np.eye(2), [[1, 0]]) == 1
    for f, h in [([], []), (np.eye(2), [[1]]), ([[1, 2]], [[1]])]:
        with pytest.raises(ValueError):
            observability_rank(f, h)


def test_smoother_against_batch_conditioning() -> None:
    # Unit random walk, unit independent measurement variance at t=1 and t=2.
    a = Gaussian([0], [[1]], 0)
    b = a.predict([0], [[1]], 1)
    c = b.update(Gaussian([1], [[1]], 1))
    d = c.predict([0], [[1]], 2)
    e = d.update(Gaussian([3], [[1]], 2))
    result = rts_smooth([a, c, e], [b, d], [np.eye(1), np.eye(1)])
    joint = Gaussian([0, 0, 0], [[1, 1, 1], [1, 2, 2], [1, 2, 3]], 0)
    batch = joint.condition(Gaussian([1, 3], np.eye(2), 0), np.eye(3)[1:])
    assert_allclose([r.mean[0] for r in result], batch.mean)
    assert_allclose([r.cov[0, 0] for r in result], batch.cov.diagonal())
    assert [r.stamp_ns for r in result] == [0, 1, 2]
    assert result[-1] is e
    assert a.mean[0] == 0


def test_nonidentity_transition_and_invalid_intervals() -> None:
    a = Gaussian([1, 2], np.eye(2), 0)
    f = np.array([[1, 1], [0, 1]])
    p = Gaussian(f @ a.mean, f @ f.T, 1)
    exact = Gaussian([5, 3], np.zeros((2, 2)), 1)
    start, _ = rts_smooth([a, exact], [p], [f])
    assert_allclose(start.mean, [2, 3])
    assert_allclose(start.cov, 0, atol=1e-14)
    assert rts_smooth([a], [], []) == (a,)
    with pytest.raises(ValueError, match="interval"):
        rts_smooth([a, exact], [], [])
    with pytest.raises(ValueError, match="interval"):
        rts_smooth([a, exact], [a], [f])
    with pytest.raises(ValueError, match="negative"):
        rts_smooth([a, exact], [p], [2 * f])
