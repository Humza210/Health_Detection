"""
setuptools entry point for the agile_audio C++ extension.

Builds the Tessera audio kernel — log-mel spectrogram extractor + DSA
primitives (RingBuffer, TopKHeap) — into a single pybind11 extension
module loaded at runtime by the Adolescent voice-paralinguistic
pipeline. Built by default — requirements.txt lists ./cpp_modules_audio
as a path requirement. If the extension isn't importable,
services/audio_features.py auto-falls-back to a NumPy / librosa path, so
a failed build doesn't break the deploy.
"""
from __future__ import annotations

import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


def _compile_args() -> list[str]:
    if sys.platform == "win32":
        return ["/O2", "/fp:fast", "/std:c++17"]
    return [
        "-O3",
        "-ffast-math",
        "-fvisibility=hidden",
        "-std=c++17",
    ]


ext_modules = [
    Pybind11Extension(
        "agile_audio",
        ["src/fft.cpp", "src/spectrogram.cpp", "src/bindings.cpp"],
        include_dirs=["include"],
        cxx_std=17,
        extra_compile_args=_compile_args(),
    ),
]

setup(
    name="agile_audio",
    version="0.1.0",
    description="Native (C++17 / pybind11) audio kernel — log-mel + DSA — for Tessera Adolescent",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
