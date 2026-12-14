"""Local Gaussian state updates in a caller-selected, fixed reference frame."""

from dataclasses import dataclass
from math import cos, isfinite, pi, sin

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


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Gaussian:
    """An immutable Euclidean mean and full covariance in one frame, with time in ns."""

    mean: Array
    cov: Array
    stamp_ns: int
    frame: str

    def __init__(
        self, mean: ArrayLike, cov: ArrayLike, stamp_ns: int, frame: str = "world"
    ) -> None:
        x = _array(mean)
        if x.ndim != 1 or not x.size:
            raise ValueError("Expected a nonempty state vector")
        _stamp(stamp_ns)
        if not isinstance(frame, str) or not frame.strip():
            raise ValueError("Missing frame")
        object.__setattr__(self, "mean", _frozen(x))
        object.__setattr__(self, "cov", _frozen(_covariance(cov, len(x))))
        object.__setattr__(self, "stamp_ns", stamp_ns)
        object.__setattr__(self, "frame", frame)

    def predict(
        self,
        delta: ArrayLike,
        process_cov: ArrayLike,
        stamp_ns: int,
        *,
        yaw_index: int | None = None,
    ) -> "Gaussian":
        """Add an independent fixed-frame increment with its integrated covariance."""
        _stamp(stamp_ns)
        if stamp_ns <= self.stamp_ns:
            raise ValueError("Prediction must advance time")
        u = _array(delta)
        if u.shape != self.mean.shape:
            raise ValueError("Increment dimension mismatch")
        cov = self.cov + _covariance(process_cov, len(u))
        return Gaussian(_wrap(self.mean + u, yaw_index), cov, stamp_ns, self.frame)

    def update(self, observation: "Gaussian", *, yaw_index: int | None = None) -> "Gaussian":
        """Full-state Kalman update with conditionally independent observation error."""
        return self._combine(observation, 1.0, 1.0, yaw_index)

    def condition(self, observation: "Gaussian", matrix: ArrayLike) -> "Gaussian":
        """Update from independent linear measurements z = Hx + noise in this frame."""
        return self._combine(observation, 1.0, 1.0, None, _array(matrix))

    def intersect(
        self, other: "Gaussian", weight: float, *, yaw_index: int | None = None
    ) -> "Gaussian":
        """Covariance intersection for unknown cross-correlation. Weight belongs to self."""
        if not isfinite(weight) or not 0 < weight < 1:
            raise ValueError("Use an interior weight in (0,1)")
        return self._combine(other, weight, 1.0 - weight, yaw_index)

    def _combine(
        self,
        obs: "Gaussian",
        prior_weight: float,
        obs_weight: float,
        yaw_index: int | None,
        matrix: Array | None = None,
    ) -> "Gaussian":
        if self.stamp_ns != obs.stamp_ns or self.frame != obs.frame:
            raise ValueError("Require matching timestamp and frame")
        h = np.eye(len(self.mean)) if matrix is None else matrix
        if h.shape != (len(obs.mean), len(self.mean)):
            raise ValueError("Measurement dimension mismatch")
        # Scaling both covariances implements weighted information fusion.
        p = self.cov / prior_weight
        r = obs.cov / obs_weight
        innovation = _wrap(obs.mean - h @ self.mean, yaw_index)
        return self._correct(p, r, h, innovation, yaw_index)

    def _correct(
        self, p: Array, r: Array, h: Array, innovation: Array, yaw_index: int | None
    ) -> "Gaussian":
        """Apply a validated linearized innovation and Joseph covariance correction."""
        cross = p @ h.T
        try:
            factor = np.linalg.cholesky(h @ cross + r)
            gain = np.linalg.solve(factor.T, np.linalg.solve(factor, cross.T)).T
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular innovation covariance") from exc
        residual = np.eye(len(self.mean)) - gain @ h
        # Joseph form keeps both nonnegative contributions explicit.
        cov = residual @ p @ residual.T + gain @ r @ gain.T
        posterior = _wrap(self.mean + gain @ innovation, yaw_index)
        return Gaussian(posterior, cov, self.stamp_ns, self.frame)


def project_point(ego: Gaussian, xy: ArrayLike, sensor_cov: ArrayLike) -> Gaussian:
    """Propagate ego (x,y,yaw) and independent body-frame point noise into ego.frame."""
    point = _array(xy)
    if ego.mean.shape != (3,) or point.shape != (2,):
        raise ValueError("Expected a planar pose and a planar point")
    yaw = float(ego.mean[2])
    c, s = cos(yaw), sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    displacement = rotation @ point
    dx, dy = displacement
    jacobian = np.array([[1.0, 0.0, -dy], [0.0, 1.0, dx]])
    cov = jacobian @ ego.cov @ jacobian.T + rotation @ _covariance(sensor_cov, 2) @ rotation.T
    return Gaussian(ego.mean[:2] + displacement, cov, ego.stamp_ns, ego.frame)


def predict_velocity(state: Gaussian, stamp_ns: int, acceleration_sigma_mps2: float) -> Gaussian:
    """Propagate [x,y,vx,vy] with one independent constant acceleration draw per step."""
    _stamp(stamp_ns)
    if state.mean.shape != (4,) or stamp_ns <= state.stamp_ns:
        raise ValueError("Need a planar position/velocity state and a future timestamp")
    if not isfinite(acceleration_sigma_mps2) or acceleration_sigma_mps2 < 0:
        raise ValueError("Invalid acceleration uncertainty")
    dt = (stamp_ns - state.stamp_ns) * 1e-9
    transition = np.eye(4)
    transition[:2, 2:] = np.eye(2) * dt
    g = np.vstack((np.eye(2) * (0.5 * dt * dt), np.eye(2) * dt)) * acceleration_sigma_mps2
    return Gaussian(
        transition @ state.mean,
        transition @ state.cov @ transition.T + g @ g.T,
        stamp_ns,
        state.frame,
    )
