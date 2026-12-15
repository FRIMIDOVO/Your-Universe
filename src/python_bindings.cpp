#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "universe.h"
#include "analyzer.h"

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
        .def("window_should_close", &Universe::window_should_close)

        .def("density_profile", [](Universe& u,
            py::array_t<float> bin_r,
            py::array_t<float> b_density,
            py::array_t<float> dm_density
        ) {
            // Проверка размера
            const int N = Analyzer::NUM_BINS;
            if (bin_r.size() != N || b_density.size() != N || dm_density.size() != N) {
                throw std::runtime_error("density_profile: arrays must have size " + std::to_string(N));
            }

            // mutable_unchecked<1> — быстрый доступ к буферу
            auto r = bin_r.mutable_unchecked<1>();
            auto b = b_density.mutable_unchecked<1>();
            auto d = dm_density.mutable_unchecked<1>();

            u.density_profile(r.mutable_data(0), b.mutable_data(0), d.mutable_data(0));
        },
        py::arg("bin_r"), py::arg("b_density"), py::arg("dm_density"),
        py::call_guard<py::gil_scoped_release>(),
        "density_profile: заполняет numpy-массивы (размер 100)")

        .def("rotation_curve", [](Universe& u,
            py::array_t<float> r_b,
            py::array_t<float> b_tang_vel,
            py::array_t<float> r_dm,
            py::array_t<float> dm_tang_vel
        ) {
            const int N = Analyzer::NUM_BINS;
            if (r_b.size() != N || b_tang_vel.size() != N ||
                r_dm.size() != N || dm_tang_vel.size() != N) {
                throw std::runtime_error("rotation_curve: arrays must have size " + std::to_string(N));
            }

            auto rb = r_b.mutable_unchecked<1>();
            auto bv = b_tang_vel.mutable_unchecked<1>();
            auto rd = r_dm.mutable_unchecked<1>();
            auto dv = dm_tang_vel.mutable_unchecked<1>();

            u.rotation_curve(rb.mutable_data(0), bv.mutable_data(0),
                             rd.mutable_data(0), dv.mutable_data(0));
        },
        py::arg("r_b"), py::arg("b_tang_vel"), py::arg("r_dm"), py::arg("dm_tang_vel"),
        py::call_guard<py::gil_scoped_release>(),
        "rotation_curve: заполняет numpy-массивы (размер 100)");
}