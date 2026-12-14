# robotics-belief

Keep local state estimates and their uncertainty together across localization,
perception, mapping and prediction. A `Gaussian` stores a vector, full covariance,
nanosecond timestamp and reference frame. Each operation returns a new estimate.
The Python package requires Python 3.14 and NumPy 2.3.3 or later in the 2.x series.

## Package layout

Use the public imports from `robotics_belief` in applications.
[Gaussian state](src/robotics_belief/gaussian.py) and
[nonlinear updates](src/robotics_belief/ekf.py) share the same
[input validation](src/robotics_belief/_validation.py).
[Offline smoothing](src/robotics_belief/smoothing.py) and the forward
filters reuse the [gain and covariance calculations](src/robotics_belief/_kalman.py).
[Diagnostics](src/robotics_belief/diagnostics.py) contains consistency
and rank checks. The existing `robotics_belief.diagnostics.rts_smooth`
import remains available.

## Pose and map points

[View the example](examples/guide/pose_update.py)

```sh
uv run --locked examples/guide/pose_update.py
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

[View the example](examples/guide/moving_tracks.py)

```sh
uv run --locked examples/guide/moving_tracks.py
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

[View the example](examples/guide/consistency.py)

```sh
uv run --locked examples/guide/consistency.py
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

## Extended Kalman filtering

Use `ekf_predict` and `ekf_update` for differentiable nonlinear models with
independent additive errors. Each callback receives a read-only state mean.
Return the predicted vector and its Jacobian evaluated at that same mean.
Pass controls, time increments and landmark locations through the callback.

[View the example](examples/guide/odometry.py)

```sh
uv run --locked examples/guide/odometry.py
```

This example uses world XY metres, yaw radians and a 100 ms interval. Supply
the integrated process covariance in predicted state coordinates. For an
n-state model the transition Jacobian is n by n. A measurement of size m
needs an m by n Jacobian and m by m measurement covariance. Measurements
must share the prior timestamp and reference frame label. The observation
model defines sensor coordinates and units. `bearing_index` wraps the
measurement innovation, while `yaw_index` wraps the returned state.
The approximation assumes a single local mode and a nonsingular innovation
covariance. Association, gating and model singularities remain caller concerns.

Run `uv run --no-sync pytest -qs tests/test_ekf.py` for analytic checks,
finite-difference Jacobian checks and a 100-step simulated range-bearing
example. Seed 41 gave planar RMSE 0.0887 m with the landmark correction
and 0.2178 m with odometry alone. This is one synthetic trajectory.

## Compare estimators

```sh
uv run --locked robotics-belief methods
uv run --locked robotics-belief run --method kalman --seed 41
uv run --locked robotics-belief compare --methods raw kalman rts --seed 41
```

The same seed generates one world-frame XY track and noisy position
observations at 10 Hz. The initial state has independent position and
velocity uncertainties of 0.5 m and 0.5 m/s per axis. Independent Gaussian
acceleration draws of 0.8 m/s² per axis are held for each 0.1 s step.
Position noise is independent across time and axes. A JSON file passed
via `--config` accepts integer `samples` (3–2000, default 120) and
`noise_mm` (1–10000, default 200) for the sensor standard deviation.

Raw uses each observation directly. Kalman uses only current and past
observations. RTS is an offline backward pass using future observations.
All three report radial position RMSE and p95 error in metres, mean
two-dimensional NEES (nominal expectation 2) and the fraction of reference
positions inside the nominal 95% ellipse. A single correlated trajectory
cannot establish calibration on unseen motion.

## Native warehouse localization

The [C++20 header](include/robotics_belief/planar.hpp) is independent of Python.
Wheel installs place it under the environment's `include/robotics_belief`
directory. Compile with `-I"$VIRTUAL_ENV/include"` in an activated environment.
For an editable checkout, use `-Iinclude` from the repository root.
Building this package from source now requires a C++20 compiler. The extension
uses pybind11 and leaves the general Gaussian, EKF and smoothing APIs unchanged.
Use `robotics_belief.native.PlanarFilter(initial_mean, initial_variance,
length, wall, estimation, belief)` for a single simulated episode. The initial
world XY mean is in metres, with independent equal variances in m². The prior
walls are X = 0 and length, Y = ±wall. Yaw is fixed at zero.

Pass `step(ns, delta, scan)` a simulation timestamp (integer nanoseconds), an
independent integrated XY odometry increment and an N by 2 float32 or float64
NumPy array of local ray endpoints in metres. Start at zero (no prediction)
and strictly increase time. Each later tick adds 1.5 mm process noise per
axis regardless of interval. Empty scans predict only.

Each axis needs at least 12 wall offsets within 23 cm of the prediction.
Choose `median` or `trimmed-mean` (20% from each tail). Both assume independent
axis fixes with 1 cm standard deviation. Choose `gaussian` for ordinary updates or `robust` to
inflate each observation variance by 1 + NIS / 6.25. The result
contains mean, covariance, fix count, pre-inflation NIS values in X then Y
order skipping missing fixes, planner margin in metres (twice the square root
of the covariance trace) and a localized flag for margins below 20 cm.
The [differential test](tests/test_native.py) exercises all four combinations.

## Native planar motion filter

[MotionFilter](include/robotics_belief/motion.hpp) maintains a 2 × 2
position and velocity covariance per axis in a fixed XY frame. Supply
nanosecond timestamps, metres, metres per second and per-axis variances.
Each interval assumes one independent constant acceleration draw. The
optional position fix has independent, isotropic errors. Missing fixes
propagate uncertainty and return no innovation score. Use zero velocity,
zero velocity variance and zero acceleration variance for a position
estimate driven only by measured world-frame displacement. Account for
heading uncertainty in the displacement variance. Correlated rays from
a scan should be combined into one fix before calling the filter.

[The numerical example](tests/cpp/motion.cpp) checks coupled covariance,
position-only odometry, rejected observations and missing data.
