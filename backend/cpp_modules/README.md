# Native image preprocessor

Optional C++17 / pybind11 extension that speeds up the resize + normalize
step in the inference pipeline. The Python service runs fine without it;
the runtime auto-detects the module.

## Build

```bash
pip install pybind11
cd backend/cpp_modules
cmake -S . -B build -DPython3_EXECUTABLE=$(which python)
cmake --build build --config Release -j
cp build/agile_image*.so ../app/    # or anywhere on PYTHONPATH
```
