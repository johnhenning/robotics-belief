#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace robotics_belief {

// World XY positions (m), velocities (m/s) and per-axis variances. The two
// axes are independent. A single fix can represent several correlated rays.
using XY = std::array<double, 2>;

struct MotionEstimate {
    XY position, velocity;
    double variance, velocity_variance, cross;
    std::optional<double> nis;
};

class MotionFilter {
    MotionEstimate state_;
    std::int64_t stamp_;

    static void check(XY point) {
        if (!std::isfinite(point[0]) || !std::isfinite(point[1]))
            throw std::invalid_argument("Expected finite XY data");
    }

    static void variance(double value) {
        if (!(value >= 0 && std::isfinite(value)))
            throw std::invalid_argument("Invalid variance");
    }

  public:
    MotionFilter(std::int64_t ns, XY position, double position_var,
                 XY velocity = {}, double velocity_var = 0.)
        : state_{position, velocity, position_var, velocity_var, 0., {}}, stamp_(ns) {
        check(position);
        check(velocity);
        variance(position_var);
        variance(velocity_var);
        if (ns < 0) throw std::invalid_argument("Negative stamp");
    }

    const MotionEstimate& state() const { return state_; }

    // Constant velocity with independent piecewise-constant acceleration.
    // Use zero velocity variance and acceleration for an odometry-only prior.
    MotionEstimate step(std::int64_t ns, double acceleration_var,
                        std::optional<XY> observation, double measurement_var,
                        XY odometry = {}, double displacement_var = 0.) {
        if (ns <= stamp_) throw std::invalid_argument("Expected increasing timestamp");
        variance(acceleration_var);
        variance(displacement_var);
        variance(measurement_var);
        check(odometry);
        const double dt = (ns - stamp_) * 1e-9, h = 0.5 * dt * dt;
        auto out = state_;
        out.nis.reset();
        for (int i = 0; i < 2; ++i)
            out.position[i] += dt * out.velocity[i] + odometry[i];
        const double p = out.variance + 2 * dt * out.cross + dt * dt * out.velocity_variance
                         + h * h * acceleration_var + displacement_var;
        const double c = out.cross + dt * out.velocity_variance + h * dt * acceleration_var;
        const double v = out.velocity_variance + dt * dt * acceleration_var;
        out.variance = p;
        out.cross = c;
        out.velocity_variance = v;
        if (observation) {
            check(*observation);
            const double s = p + measurement_var;
            if (!(s > 0 && std::isfinite(s))) throw std::invalid_argument("Singular innovation");
            const double kp = p / s, kv = c / s;
            double score = 0.;
            for (int i = 0; i < 2; ++i) {
                const double residual = (*observation)[i] - out.position[i];
                score += residual * residual / s;
                out.position[i] += kp * residual;
                out.velocity[i] += kv * residual;
            }
            // Joseph form, retaining the position-velocity covariance.
            out.variance = (1 - kp) * (1 - kp) * p + kp * kp * measurement_var;
            out.cross = (1 - kp) * (c - kv * p) + kp * kv * measurement_var;
            out.velocity_variance = v - 2 * kv * c + kv * kv * s;
            if (!std::isfinite(score)) throw std::invalid_argument("Non-finite innovation");
            out.nis = score;
        }
        check(out.position);
        check(out.velocity);
        variance(out.variance);
        variance(out.velocity_variance);
        if (!std::isfinite(out.cross)) throw std::invalid_argument("Non-finite covariance");
        stamp_ = ns;
        return state_ = out;
    }
};
} // namespace robotics_belief
