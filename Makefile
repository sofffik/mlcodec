# Optional shortcuts. Everything here is a plain Python command, so Windows users can run it without make:
#   python bench.py [model.safetensors] [--base base.safetensors]
#   python -m pytest tests -q
#   python tools/build_llms_full.py
PY ?= python
MODEL ?=
BASE ?=

.PHONY: bench test docs

bench:
	$(PY) bench.py $(MODEL) $(if $(BASE),--base $(BASE))

test:
	$(PY) -m pytest tests -q

docs:
	$(PY) tools/build_llms_full.py
