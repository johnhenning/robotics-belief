import json

import pytest

from robotics_belief.methods import methods


def test_paired_estimates_and_smoother_endpoint() -> None:
    results = {m.name: m.run(41, {}) for m in methods()}
    raw, filtered, smoothed = (results[k] for k in ("raw", "kalman", "rts"))
    assert (
        raw["metrics"]["xy_rmse_m"]
        > filtered["metrics"]["xy_rmse_m"]
        > smoothed["metrics"]["xy_rmse_m"]
    )
    assert filtered["last_xy_m"] == smoothed["last_xy_m"]
    assert smoothed["uses_future_samples"] and not filtered["uses_future_samples"]
    for method in methods():
        result = results[method.name]
        json.dumps(result, allow_nan=False)
        assert result == method.run(41, {})
        assert 0 < result["metrics"]["coverage_95"] <= 1
        assert result["metrics"]["mean_xy_nees"] > 0


def test_scaling_and_invalid_options() -> None:
    raw = methods()[0]
    low = raw.run(1, {"noise_mm": 10})["metrics"]
    high = raw.run(1, {"noise_mm": 100})["metrics"]
    assert high["xy_rmse_m"] == pytest.approx(10 * low["xy_rmse_m"])
    assert high["mean_xy_nees"] == pytest.approx(low["mean_xy_nees"])
    for method in methods():
        for bad in ({"noise_mm": False}, {"samples": 2}, {"noise_mm": -1}, {"truth": True}):
            with pytest.raises(ValueError):
                method.run(1, bad)
