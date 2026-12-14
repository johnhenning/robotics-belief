from math import pi

import numpy as np
import pytest

from robotics_belief import Gaussian, nees, nis, observability_rank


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
