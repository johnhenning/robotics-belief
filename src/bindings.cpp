#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "robotics_belief/planar.hpp"

namespace py = pybind11;
using namespace pybind11::literals;
using robotics_belief::PlanarFilter;
using robotics_belief::Point;

namespace {
double number(py::handle value) {
    if (PyFloat_Check(value.ptr()) || PyLong_CheckExact(value.ptr()))
        return py::cast<double>(value);
    const auto scalar = py::array::ensure(value);
    if (!scalar || scalar.ndim() != 0 || (scalar.dtype().kind() != 'f' &&
        scalar.dtype().kind() != 'i' && scalar.dtype().kind() != 'u'))
        throw py::value_error("Expected a real number");
    return py::cast<double>(value);
}

Point pair(py::sequence values) {
    if (values.size() != 2) throw py::value_error("Expected an XY pair");
    return {number(values[0]), number(values[1])};
}

py::dict step(PlanarFilter& filter, py::object ns, py::sequence delta, py::array scan) {
    if (!PyLong_CheckExact(ns.ptr()))
        throw py::value_error("Expected integer nanoseconds");
    if (scan.ndim() != 2 || scan.shape(1) != 2 || scan.dtype().kind() != 'f' ||
        (scan.itemsize() != 4 && scan.itemsize() != 8))
        throw py::value_error("Expected an N by 2 float32 or float64 scan");
    py::array_t<double, py::array::c_style | py::array::forcecast> data(scan);
    std::vector<Point> points(scan.shape(0));
    static_assert(sizeof(Point) == 2 * sizeof(double));
    if (!points.empty()) std::memcpy(points.data(), data.data(), data.nbytes());
    const auto stamp = PyLong_AsLongLong(ns.ptr());
    if (PyErr_Occurred()) throw py::error_already_set();
    auto result = filter.step(stamp, pair(delta), points);
    return py::dict("mean"_a=result.mean, "cov"_a=result.cov, "fixes"_a=result.nis.size(),
                    "nis"_a=result.nis, "planner_margin"_a=result.planner_margin,
                    "localized"_a=result.localized);
}
}  // namespace

PYBIND11_MODULE(native, m) {
    py::class_<PlanarFilter>(m, "PlanarFilter")
        .def(py::init([](py::sequence mean, py::object variance, py::object length, py::object wall,
                         const std::string& estimation, const std::string& belief) {
            return PlanarFilter(pair(mean), number(variance), number(length), number(wall),
                                estimation, belief);
        }), "initial_mean"_a, "initial_variance"_a, "length"_a, "wall"_a, "estimation"_a, "belief"_a)
        .def("step", &step, "ns"_a, "delta"_a, "scan"_a.noconvert());
}
