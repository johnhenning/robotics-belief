# robotics-belief

Keep local state estimates and their uncertainty together across localization,
perception, mapping and prediction. A `Gaussian` stores a vector, full covariance,
nanosecond timestamp and reference frame. Each operation returns a new estimate.
The Python package requires Python 3.12 and NumPy 1.26.

## Pose and map points

```python
import numpy as np
from robotics_belief import Gaussian, predict_velocity, project_point

# Position in metres, yaw in radians. Covariances contain variances.
pose = Gaussian([0, 0, 0], np.diag([0.04, 0.04, 0.01]), 0)
t = 100_000_000
prior = pose.predict([0.1, 0, 0.01], np.diag([0.01, 0.01, 0.001]), t, yaw_index=2)
fix = Gaussian([0.09, 0.02, 0.015], np.diag([0.01, 0.01, 0.005]), t)
ego = prior.update(fix, yaw_index=2)
point = project_point(ego, [4, -1], np.diag([0.01, 0.04]))
print(point.mean, point.cov, point.frame, point.stamp_ns)
```

- `predict` adds a fixed-frame increment and its independent, integrated process
  covariance. Rotate body odometry first and account for uncertainty in that
  rotation. Time must strictly advance. The caller synchronizes clocks.
- `update` fuses an independent full-state observation. The optional yaw index
  enables wrapping of innovations and returned angles into `[-pi, pi)`. This
  local approximation assumes a single mode with small angular uncertainty.
- `project_point` transforms an independent body-frame sensor point with the
  planar pose into the pose frame. For the rotated displacement `(dx, dy)`,
  the pose Jacobian has rows `[1, 0, -dy]` and `[0, 1, dx]`. The result combines
  the full pose contribution with the rotated sensor covariance. Yaw error
  thus contributes more lateral uncertainty for distant objects.

## Moving tracks

```python
track = Gaussian([4, 1, 1, 0], np.diag([0.04, 0.04, 1, 1]), 0)
forecast = predict_velocity(track, t, acceleration_sigma_mps2=1.5)
measured = Gaussian([4.2, 0.9], np.diag([0.01, 0.01]), t)
corrected = forecast.condition(measured, np.eye(2, 4))
```

Velocity prediction uses `[x, y, vx, vy]` in metres and metres per second.
Each interval draws a new independent, isotropic acceleration held constant
for that step. Its effects on position and velocity share the same noise.
Adjust the acceleration standard deviation to the sampling interval and task.
`condition(z, H)` implements an independent linear observation `z = Hx + noise`.
Here the observation measures position, and position–velocity correlations
let the filter correct velocity as well. Use linear coordinates for this API.

## Data association and correlation

The caller handles identity, outlier rejection, ordering and frame transforms.
All fusions require matching frame labels and timestamps. Updates use a Cholesky solve
for the gain and the Joseph form for posterior covariance. Inputs must have
finite means and symmetric positive semidefinite covariance. Singular
innovation covariance raises `ValueError`.

Multiple points from the same pose share its error. A previous track and a new
estimate derived from its history also share evidence. An independent Kalman
update on duplicate information can halve the reported variance. For two
consistent estimates of the same full state with unknown cross-correlation,
`a.intersect(b, weight=0.5)` applies covariance intersection. The weight in
`(0, 1)` belongs to `a` and is chosen by the caller. For invertible covariances
the fused precision is the weighted average of the two precisions. Prefer a
joint estimator when cross-covariances are available. Projected points here
are marginals only. This package does not maintain a joint map or calibrate
sensor noise.

## Validation

```sh
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest -qs
uv build --wheel
```

The tests compare fused distributions to analytic solutions, check the yaw
branch cut, exercise singular and invalid inputs, and compare first-order
projection with 100,000 nonlinear samples (seed 39). For that small-angle
synthetic case, the local relative Frobenius covariance error was 0.21%.
Real sensor calibration, multi-object association and closed-loop robotics
performance remain untested here.

## Consistency and observability

```python
from robotics_belief import Gaussian, nees, nis, observability_rank

# World x in metres, velocity in m/s. A position measurement arrives at 1 s.
prior = Gaussian([2, 1], [[0.4, 0.1], [0.1, 0.2]], 1_000_000_000)
fix = Gaussian([2.2], [[0.09]], prior.stamp_ns)
h = [[1, 0]]
print(nis(prior, fix, h))
print(observability_rank([[1, 1], [0, 1]], h))
posterior = prior.condition(fix, h)
print(nees(posterior, [2.1, 0.9], stamp_ns=prior.stamp_ns, frame="world"))
```

NIS scores an independent linear observation against the prior. NEES uses
a synchronized exact reference for evaluation only. Both return dimensionless
squared Mahalanobis distances. Under a correctly specified nonsingular
Gaussian model their expectations are the measurement and state dimensions,
respectively. Consecutive samples may be correlated. Optional yaw indices
apply to residuals in radians. The rank test stacks H through H F^(n-1)
for a discrete linear time-invariant model with n states. Scale units before
interpreting numerical rank for ill-conditioned models.

## Fixed-interval smoothing

`rts_smooth(filtered, predicted, transitions)` takes n consecutive posterior
beliefs and n−1 one-step priors and transition matrices. Element k of
`predicted` must be the forecast from filtered state k to time k+1, before
the next update. Use the exact transition from that step, a common fixed
frame, Euclidean coordinates and independent additive Gaussian process and
measurement errors. Each predicted covariance must be positive definite.
The returned tuple contains smoothed marginals in chronological order.
These incorporate future measurements and belong only in offline analysis.
