cmake_minimum_required(VERSION 3.18)
project(agile_image LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Build: pip install pybind11, then
#   cmake -S . -B build -DPython3_EXECUTABLE=$(which python)
#   cmake --build build --config Release -j
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(agile_image
    src/image_processor.cpp
    src/bindings.cpp
)

target_include_directories(agile_image PRIVATE include)
target_compile_options(agile_image PRIVATE -O3 -Wall -Wextra)
