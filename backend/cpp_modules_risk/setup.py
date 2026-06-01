"""setuptools entry point for the tessera_risk C++ extension."""
from __future__ import annotations

import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


def _compile_args() -> list[str]:
    if sys.platform == "win32":
        return ["/O2", "/std:c++17"]
    return ["-O3", "-fvisibility=hidden", "-std=c++17"]


ext_modules = [
    Pybind11Extension(
        "tessera_risk",
        ["src/risk_window.cpp", "src/bindings.cpp"],
        include_dirs=["include"],
        cxx_std=17,
        extra_compile_args=_compile_args(),
    ),
]

setup(
    name="tessera_risk",
    version="0.1.0",
    description="Native sliding-window risk densitometer for Tessera",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
