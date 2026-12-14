import numpy as np
import pytest
from numpy.testing import assert_allclose

from robotics_belief import Gaussian, diagnostics, rts_smooth, smoothing


def test_smoother_public_imports() -> None:
    assert diagnostics.rts_smooth is smoothing.rts_smooth is rts_smooth


def test_singular_prior_is_rejected() -> None:
    initial = Gaussian([0], [[0]], 0)
    prior = initial.predict([0], [[0]], 1)
    with pytest.raises(ValueError, match="positive definite"):
        rts_smooth([initial, prior], [prior], [np.eye(1)])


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
