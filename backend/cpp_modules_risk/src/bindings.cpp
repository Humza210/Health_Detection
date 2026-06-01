#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "risk_window.hpp"

namespace py = pybind11;

PYBIND11_MODULE(tessera_risk, m) {
    m.doc() = "Sliding-window risk densitometer (C++ accelerated). "
              "Mirrors app.services.risk_window in pure Python — "
              "the runtime tries this native module first and falls "
              "back to the Python implementation when unavailable.";

    py::class_<tessera_risk::RiskWindow>(m, "RiskWindow")
        .def(py::init<double>(), py::arg("window_sec") = 300.0)
        .def("add", &tessera_risk::RiskWindow::add,
             py::arg("timestamp_sec"), py::arg("severity"))
        .def("count_at_least", &tessera_risk::RiskWindow::count_at_least,
             py::arg("min_severity"))
        .def("total", &tessera_risk::RiskWindow::total)
        .def("escalation_slope", &tessera_risk::RiskWindow::escalation_slope,
             py::arg("min_severity"), py::arg("now_sec"))
        .def("snapshot", &tessera_risk::RiskWindow::snapshot)
        .def("expire", &tessera_risk::RiskWindow::expire, py::arg("now_sec"))
        .def_property_readonly("window_sec", &tessera_risk::RiskWindow::window_sec);
}
