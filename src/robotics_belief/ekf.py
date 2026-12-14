"""First-order prediction and correction with independent additive Gaussian errors."""

from collections.abc import Callable

from numpy.typing import ArrayLike

from .gaussian import Array, Gaussian, _array, _covariance, _stamp, _wrap

Model = Callable[[Array], tuple[ArrayLike, ArrayLike]]


def _linearize(model: Model, mean: Array, size: int) -> tuple[Array, Array]:
    output, jacobian = model(mean)
    value, matrix = _array(output), _array(jacobian)
    if value.shape != (size,) or matrix.shape != (size, len(mean)):
        raise ValueError("Model output or Jacobian dimension mismatch")
    return value, matrix


def ekf_predict(
    state: Gaussian,
    model: Model,
    process_cov: ArrayLike,
    stamp_ns: int,
    *,
    yaw_index: int | None = None,
) -> Gaussian:
    """Propagate using (f(x), df/dx) and integrated process covariance in output coordinates."""
    _stamp(stamp_ns)
    if stamp_ns <= state.stamp_ns:
        raise ValueError("Prediction must advance time")
    noise = _covariance(process_cov, len(state.mean))
    predicted, f = _linearize(model, state.mean, len(state.mean))
    cov = f @ state.cov @ f.T + noise
    return Gaussian(_wrap(predicted, yaw_index), cov, stamp_ns, state.frame)


def ekf_update(
    prior: Gaussian,
    observation: Gaussian,
    model: Model,
    *,
    yaw_index: int | None = None,
    bearing_index: int | None = None,
) -> Gaussian:
    """Correct using (h(x), dh/dx). Angle indices refer to state and measurement separately."""
    if prior.stamp_ns != observation.stamp_ns or prior.frame != observation.frame:
        raise ValueError("Require matching timestamp and frame")
    expected, h = _linearize(model, prior.mean, len(observation.mean))
    innovation = _wrap(observation.mean - expected, bearing_index)
    return prior._correct(prior.cov, observation.cov, h, innovation, yaw_index)
