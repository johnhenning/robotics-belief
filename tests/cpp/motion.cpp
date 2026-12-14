#include <robotics_belief/motion.hpp>

#include <cassert>
#include <limits>

using namespace robotics_belief;

int main() {
    constexpr auto second = 1'000'000'000;
    MotionFilter moving(0, {1, 2}, 1., {3, -1}, 2.);
    auto a = moving.step(second, 4., std::nullopt, 0.);
    assert(a.position == XY({4., 1.}) && a.variance == 4. && !a.nis);
    assert(a.cross == 4. && a.velocity_variance == 6.);
    // At 2 s, predicted position (7,0), P = [[18,10],[10,6]] per axis.
    auto b = moving.step(2 * second, 0., XY{9., -4.}, 2.);
    assert(std::abs(b.position[0] - 8.8) < 1e-10 && b.velocity == XY({4., -3.}));
    assert(*b.nis == 1. && std::abs(b.variance - 1.8) < 1e-10);
    assert(b.cross == 1. && b.velocity_variance == 1.);
    MotionFilter ego(0,{0,0},0.5);
    auto c = ego.step(second, 0., XY{4, -2}, 1., {2,-2}, 0.5);
    assert(c.position == XY({3., -2.}) && c.variance == 0.5 && c.velocity_variance == 0.);
    for (int i = 0; i != 4; ++i) {
        try {
            ego.step(i == 0 ? second : 2 * second, i == 1 ? -1 : 0,
                     XY{0, i == 2 ? std::numeric_limits<double>::quiet_NaN() : 0},
                     i == 3 ? -1 : 1);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    assert(ego.step(2 * second,0.,{},0.,{},0.5).variance == 1.);
    for (int i = 1; i <= 1000; ++i) {
        auto t = moving.step(2LL * second + i * 33'333'333LL, 9., XY{double(i),0.}, 0.04);
        assert(t.variance * t.velocity_variance >= t.cross * t.cross);
    }
}
