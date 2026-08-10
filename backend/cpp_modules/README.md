# Native image preprocessor

C++17 / pybind11 extension for the resize + normalize step in the
inference pipeline. `backend/requirements.txt` lists `./cpp_modules` as a
path requirement, so a normal `pip install -r requirements.txt` — which
is what `.do/app.yaml` runs — already builds and installs it. The Python
service also runs without it: `services/preprocessor.py` auto-detects the
module and falls back to a PIL/NumPy path.

## Build

Normally you do not need to do this by hand. From `backend/`, either
target builds all three extensions:

```bash
make native                                 # or:
pip install ./cpp_modules ./cpp_modules_audio ./cpp_modules_risk
```

To build just this one via setuptools:

```bash
cd backend/cpp_modules
pip install .
```

Via CMake, for iterating on the C++ itself. Note the `pybind11_DIR`
flag — without it the configure step fails with
`Could not find a package configuration file provided by "pybind11"`,
because CMake does not search the active venv's site-packages:

```bash
pip install pybind11
cd backend/cpp_modules
cmake -S . -B build \
  -DPython3_EXECUTABLE=$(which python) \
  -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build --config Release -j
cp build/agile_image*.so ../    # or anywhere on PYTHONPATH
```
