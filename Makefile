# Optional shortcuts. Everything here is a plain Python command, so Windows users can run it without make:
#   python bench.py [model.safetensors] [--base base.safetensors]
#   python -m pytest tests -q
#   python tools/build_llms_full.py
PY ?= python
MODEL ?=
BASE ?=

.DEFAULT_GOAL := bench
.PHONY: bench test docs native smoke

native:
	$(PY) build_lib.py

smoke: native
	$(PY) -m pytest -q tests/test_stubs.py tests/test_safetensors_sha256.py tests/test_format_frozen.py tests/test_cli_gguf.py tests/test_step_recovery.py

bench: native
	$(PY) bench.py $(MODEL) $(if $(BASE),--base $(BASE))

test: native
	$(PY) -m pytest tests -q

docs:
	$(PY) tools/build_llms_full.py
