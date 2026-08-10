# Native (C++17 / pybind11) extension helpers.
#
# The three extensions are already listed as path requirements in
# requirements.txt, so `pip install -r requirements.txt` — which is what
# .do/app.yaml runs at deploy time — builds and installs them. These
# targets exist for building them on their own, without reinstalling the
# rest of the dependency set.

PYTHON ?= python
NATIVE_DIRS := cpp_modules cpp_modules_audio cpp_modules_risk

.PHONY: native native-verify native-clean

# Build + install all three extensions into the active environment.
native:
	$(PYTHON) -m pip install $(addprefix ./,$(NATIVE_DIRS))

# Confirm the native modules are importable. Exits non-zero if any is
# missing, so CI or a deploy check can gate on it.
native-verify:
	$(PYTHON) -c "import agile_image, agile_audio, tessera_risk; \
	print('native extensions present:', agile_image.__name__, \
	agile_audio.__name__, tessera_risk.__name__)"

native-clean:
	$(PYTHON) -m pip uninstall -y agile_image agile_audio tessera_risk
	rm -rf $(addsuffix /build,$(NATIVE_DIRS)) $(addsuffix /*.egg-info,$(NATIVE_DIRS))
