#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "universe.h"

#include <cstring>
#include <vector>

namespace py = pybind11;

PYBIND11_MODULE(universe_py, m) {
    m.doc() = "Your Universe simulation and visualization engine";

    py::class_<Universe>(m, "Universe")
        .def(py::init<>())

        // === Simulation ===
        .def("engine_step", &Universe::engine_step,
            py::call_guard<py::gil_scoped_release>())
        .def("clear_all", &Universe::clear_all)
        .def("render", &Universe::render)

        .def("set_G", &Universe::set_G, py::arg("g"))
        .def("set_epsilon", &Universe::set_epsilon, py::arg("eps"))

        // === Configuration ===
        .def("set_dt", &Universe::set_dt, py::arg("dt"))
        .def("switch_render", &Universe::switch_render, py::arg("flag"))
        .def("switch_calculate", &Universe::switch_calculate, py::arg("flag"))

        // === SPH configuration ===
        .def("set_h", &Universe::set_h, py::arg("h"))
        .def("set_stiffness", &Universe::set_stiffness, py::arg("stiffness"))
        .def("set_rest_density", &Universe::set_rest_density, py::arg("rest_density"))
        .def("set_alpha", &Universe::set_alpha, py::arg("alpha"))
        .def("set_beta", &Universe::set_beta, py::arg("beta"))
        .def("set_gamma", &Universe::set_gamma, py::arg("gamma"))

        // === Particles ===
        .def("add_particle", &Universe::add_particle,
            py::arg("px"), py::arg("py"), py::arg("pz"),
            py::arg("vx"), py::arg("vy"), py::arg("vz"),
            py::arg("m"), py::arg("dm")
        )

        .def("get_particle_count", &Universe::get_particle_count,
            "Returns (baryon_count, dark_count)"
        )

        // === State ===
        .def("get_time", &Universe::get_time)
        .def("window_should_close", &Universe::window_should_close);
}