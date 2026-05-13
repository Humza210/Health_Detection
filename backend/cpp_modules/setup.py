"""
setuptools entry point for the agile_image C++ extension.

Uses pybind11's `Pybind11Extension` so pip picks the right Python
headers and C++ standard automatically. Optimisation flags are scoped
to the extension only.
"""
from __future__ import annotations

import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


def _compile_args() -> list[str]:
    if sys.platform == "win32":
        return ["/O2", "/fp:fast", "/std:c++17"]
    # gcc / clang on linux + macOS. SSE2 is guaranteed on x86-64, so the
    # explicit intrinsics in the source compile everywhere. `-O3` lets
    # the compiler auto-vectorise the bilinear inner loops; `-ffast-math`
    # lets it fuse mul/add into FMA where AVX/FMA is available at runtime.
    return [
        "-O3",
        "-ffast-math",
        "-fvisibility=hidden",
        "-std=c++17",
    ]


ext_modules = [
    Pybind11Extension(
        "agile_image",
        ["src/image_processor.cpp", "src/bindings.cpp"],
        include_dirs=["include"],
        cxx_std=17,
        extra_compile_args=_compile_args(),
    ),
]

setup(
    name="agile_image",
    version="0.1.0",
    description="Native image preprocessing kernel for AgileWorld",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
