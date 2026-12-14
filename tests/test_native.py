"""Exercise native localization against the scalar Gaussian warehouse reference."""

from typing import Any

import numpy as np
import pytest

from robotics_belief import Gaussian, nis
from robotics_belief.native import PlanarFilter


@pytest.mark.parametrize("estimation", ["median", "trimmed-mean"])
@pytest.mark.parametrize("belief", ["gaussian", "robust"])
def test_sequence(estimation: str, belief: str) -> None:
    rng = np.random.default_rng(41)
    pose = Gaussian([1.085, -0.07], np.eye(2) * 0.12**2, 0)
    native = PlanarFilter(pose.mean, 0.12**2, 10, 2, estimation, belief)
    for tick in range(100):
        stamp = round(tick * 1e9 / 30)
        delta = np.array([0.033, 0.0]) + rng.normal(0, 0.0015, 2)
        if tick:
            pose = pose.predict(delta, np.eye(2) * 0.0015**2, stamp)
        # Mix both walls, foreground, odd/even counts, blank scans and axis dropouts.
        scan = rng.uniform(-0.3, 0.3, (50, 2))
        for axis, limits in enumerate(((0, 10), (-2, 2))):
            n = (tick + 17 * axis) % 41
            scan[:n, axis] = (
                rng.choice(limits, n)
                - (1 + tick * 0.033 if axis == 0 else 0)
                + rng.normal(0, 0.02, n)
            )
        scan[:4] += pose.mean - 0.2
        if tick % 9 == 0:
            scan = scan[:0]
        scan = scan[::-1] if tick % 2 else scan.astype(np.float32)
        result = native.step(ns=stamp, delta=delta, scan=scan)
        scores = []
        for axis, limits in enumerate(((0, 10), (-2, 2))):
            offsets = np.concatenate([w - scan[:, axis].astype(float) for w in limits])
            good = offsets[np.abs(offsets - pose.mean[axis]) < 0.23]
            if len(good) < 12:
                continue
            trim = len(good) // 5
            location = (
                np.mean(np.sort(good)[trim:-trim])
                if estimation == "trimmed-mean"
                else np.median(good)
            )
            h = np.eye(2)[axis : axis + 1]
            fix = Gaussian([location], [[0.01**2]], stamp)
            scores.append(nis(pose, fix, h))
            if belief == "robust":
                fix = Gaussian(fix.mean, fix.cov * (1 + scores[-1] / 2.5**2), stamp)
            pose = pose.condition(fix, h)
        np.testing.assert_allclose(result["mean"], pose.mean, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["cov"], pose.cov, atol=1e-15, rtol=0)
        np.testing.assert_allclose(result["nis"], scores, atol=1e-11, rtol=0)
        assert result["fixes"] == len(scores)
        margin = 2 * float(np.sqrt(np.trace(pose.cov)))
        assert result["planner_margin"] == pytest.approx(margin, abs=1e-12)
        assert result["localized"] == (margin < 0.2)


@pytest.mark.parametrize(
    ("index", "value"),
    [
        (0, [1]),
        (0, [True, 0]),
        (0, [0, np.inf]),
        (1, np.nan),
        (1, -1),
        (2, 0),
        (3, -1),
        (4, "mean"),
        (5, "other"),
    ],
)
def test_invalid_setup(index: int, value: object) -> None:
    args: list[Any] = [[1, 0], 0.01, 10, 2, "median", "gaussian"]
    args[index] = value
    with pytest.raises(ValueError):
        PlanarFilter(*args)


def test_invalid_step_atomic() -> None:
    native = PlanarFilter([1, 0], 0.01, 10, 2, "median", "gaussian")
    scan = np.zeros((11, 2))
    scan[:, 0] = -1.1
    for ns in (-1, 1, True, 1.5, 2**80):
        with pytest.raises((ValueError, OverflowError)):
            native.step(ns, [0, 0], scan)  # pyrefly: ignore[bad-argument-type]
    for bad in (np.ones(2), np.ones((5, 1)), np.full((2, 2), np.inf), scan.astype(int)):
        with pytest.raises(ValueError):
            native.step(0, [0, 0], bad)
    a = native.step(0, [9, 9], scan)
    assert a["fixes"] == 0 and a["mean"] == [1, 0]
    with pytest.raises(ValueError):
        native.step(0, [0, 0], scan)
    with pytest.raises(ValueError):
        native.step(1, [1, np.nan], scan)
    b = native.step(1, np.zeros(2, dtype=np.float32), np.vstack((scan, scan[0])))
    assert b["fixes"] == 1 and 1.09 < b["mean"][0] < 1.1
