"""Numeric input contracts shared by state models, updates and diagnostics."""

from math import pi

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _array(data: ArrayLike) -> Array:
    if np.iscomplexobj(data):
        raise ValueError("Expected real observations")
    values = np.array(data, dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite values")
    return values


def _covariance(data: ArrayLike, size: int) -> Array:
    values = _array(data)
    if values.shape != (size, size):
        raise ValueError("Covariance dimension mismatch")
    scale = float(np.max(np.abs(values)))
    tol = 64 * np.finfo(float).eps * size * scale
    if np.max(np.abs(values - values.T)) > tol:
        raise ValueError("Asymmetric covariance")
    values = values * 0.5 + values.T * 0.5
    eigenvalues, basis = np.linalg.eigh(values)
    if eigenvalues[0] < -tol:
        raise ValueError("Covariance must be positive semidefinite")
    if eigenvalues[0] < 0:
        # Remove negative roundoff only, never regularize a bad measurement.
        values = (basis * np.maximum(eigenvalues, 0.0)) @ basis.T
    return np.asarray(values, dtype=np.float64)


def _frozen(values: Array) -> Array:
    return np.frombuffer(values.tobytes(), dtype=np.float64).reshape(values.shape)


def _wrap(vector: Array, yaw_index: int | None) -> Array:
    if yaw_index is not None:
        if type(yaw_index) is not int or not 0 <= yaw_index < len(vector):
            raise ValueError("Invalid yaw index")
        vector[yaw_index] = (vector[yaw_index] + pi) % (2 * pi) - pi
    return vector


def _stamp(stamp_ns: int) -> None:
    if type(stamp_ns) is not int or not 0 <= stamp_ns < 2**63:
        raise ValueError("Expected a nonnegative signed 64-bit nanosecond timestamp")


def _advance(previous_ns: int, stamp_ns: int) -> None:
    _stamp(stamp_ns)
    if stamp_ns <= previous_ns:
        raise ValueError("Prediction must advance time")
