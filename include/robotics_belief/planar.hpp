#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace robotics_belief {
using Point = std::array<double, 2>;

struct Estimate {
    Point mean;
    std::array<Point, 2> cov;
    std::vector<double> nis;  // Pre-inflation, X then Y, skipping missing axes.
    double planner_margin;
    bool localized;
};

// World-aligned XY metres. Independent axes stay diagonal under scalar fixes.
class PlanarFilter {
    Point mean_, variance_;
    std::array<Point, 2> walls_;
    bool trimmed_, robust_;
    std::int64_t last_ns_ = -1;

    static void check(Point p) {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]))
            throw std::invalid_argument("Expected finite XY coordinates");
    }

    double location(std::vector<double>& offsets) const {
        const auto n = offsets.size();
        if (trimmed_) {
            std::sort(offsets.begin(), offsets.end());
            const auto trim = n / 5;
            return std::accumulate(offsets.begin() + trim, offsets.end() - trim, 0.0)
                   / (n - 2 * trim);
        }
        auto middle = offsets.begin() + n / 2;
        std::nth_element(offsets.begin(), middle, offsets.end());
        if (n % 2) return *middle;
        return std::midpoint(*std::max_element(offsets.begin(), middle), *middle);
    }

public:
    PlanarFilter(Point initial_mean, double initial_variance, double length, double wall,
                 std::string_view estimation, std::string_view belief)
        : mean_(initial_mean), variance_{initial_variance, initial_variance},
          walls_{Point{0, length}, Point{-wall, wall}},
          trimmed_(estimation == "trimmed-mean"), robust_(belief == "robust") {
        check(mean_);
        check({length, wall});
        if (length <= 0 || wall <= 0 || initial_variance < 0 ||
            !std::isfinite(2 * initial_variance))
            throw std::invalid_argument("Expected positive dimensions and finite nonnegative variance");
        if ((!trimmed_ && estimation != "median") || (!robust_ && belief != "gaussian"))
            throw std::invalid_argument("Unknown estimation or belief method");
    }

    Estimate step(std::int64_t ns, Point delta, std::span<const Point> scan) {
        if ((last_ns_ < 0 && ns != 0) || ns <= last_ns_)
            throw std::invalid_argument("Start at zero and strictly advance time");
        check(delta);
        for (auto point : scan) check(point);

        // Commit only after both axes have succeeded, so a rejected step is retryable.
        Point mean = mean_, var = variance_;
        std::vector<double> offsets, scores;
        offsets.reserve(scan.size());
        for (int axis = 0; axis < 2; ++axis) {
            if (ns != 0) {
                mean[axis] += delta[axis];
                var[axis] += 0.0015 * 0.0015;
            }
            offsets.clear();
            for (double wall : walls_[axis]) {
                for (auto point : scan) {
                    const double offset = wall - point[axis];
                    if (std::abs(offset - mean[axis]) < 0.23) offsets.push_back(offset);
                }
            }
            if (offsets.size() < 12) continue;
            const double error = location(offsets) - mean[axis];
            constexpr double noise = 0.01 * 0.01;
            const double z = error / std::sqrt(var[axis] + noise);
            scores.push_back(z * z);
            const double r = robust_ ? noise * (1 + scores.back() / 6.25) : noise;
            // Scalar Cholesky solve and Joseph covariance, matching Gaussian.condition.
            const double s = std::sqrt(var[axis] + r);
            const double k = var[axis] / s / s;
            mean[axis] += k * error;
            var[axis] = (1 - k) * var[axis] * (1 - k) + k * r * k;
        }
        check(mean);
        check(var);
        const double margin = 2 * std::sqrt(var[0] + var[1]);
        mean_ = mean;
        variance_ = var;
        last_ns_ = ns;
        return {mean, {Point{var[0], 0}, Point{0, var[1]}}, std::move(scores), margin, margin < 0.2};
    }
};
}  // namespace robotics_belief
