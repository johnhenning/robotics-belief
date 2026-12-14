#include <cassert>
#include <cmath>
#include "robotics_belief/planar.hpp"

int main() {
    using namespace robotics_belief;
    PlanarFilter filter({1., 0.}, 0.01, 10, 2, "median", "gaussian");
    std::vector<Point> scan(12, {-1.1, 0.});
    const auto first = filter.step(0, {10., 5.}, scan);
    assert(first.nis.size() == 1 && std::abs(first.nis[0] - 0.01 / 0.0101) < 1e-12);
    assert(std::abs(first.mean[0] - (1. + 0.001 / 0.0101)) < 1e-12);
    assert(first.mean[1] == 0 && !first.localized);
    const auto next = filter.step(1, {0., -1.}, {});
    assert(next.mean[1] == -1. && next.nis.empty());
    try {
        filter.step(1, {}, {});
        return 1;
    } catch (const std::invalid_argument&) {}
}
