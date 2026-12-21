# Testing MLCodec

Run commands from the repository root in a fresh virtual environment. Build
the native libraries in the checkout before importing the local package.
Use Clang or GCC on Linux and macOS. On Windows install `ziglang` in the
same environment before running `build_lib.py`.

```bash
python -m pip install numpy pytest zstandard
python build_lib.py
python -m pytest -q
```

The default command collects pytest tests under `tests/`. For a quick check
of the format, CLI, type stubs and Safetensors examples, use `make smoke`.
Install PyTorch and Safetensors to exercise the corresponding integrations.
GPU checks require their supported hardware and runtime.

## Standalone programs

Some checks run at import time and call `sys.exit`. Others only execute under
`__main__`. [conftest.py](conftest.py) lists these programs explicitly so that
pytest can discover new test modules without importing the programs.
Run the following checks as separate Python processes.

### Storage, numerical data and integrations

```bash
python tests/test_auto_profile.py
python tests/test_coded_ref.py
python tests/test_rules.py
python tests/test_rules_c.py
python tests/test_hooks.py
python tests/test_integrations.py
```

### GGUF

Install the optional `gguf` package to generate fixtures and compare against
its reference implementation. The archive CLI itself only needs `zstandard`
in addition to the base installation.

```bash
python -m pip install gguf
python tests/test_gguf_law.py
python tests/test_gguf_repo.py
python tests/test_ggufq_c.py
```

The dedicated `test_gguf_fuzz.py` program is also separate from pytest.

### Distributed checkpoints

Use a PyTorch build with CPU Gloo and the distributed checkpoint APIs.
The resharding check starts local worker processes. Running
`test_torch_ckpt.py` directly also exercises its additional end-to-end path.

```bash
python tests/test_distributed_resharded.py
python tests/test_torch_ckpt.py
```

## Format compatibility

`python tests/test_format_frozen.py` verifies that the stored version 1
fixtures decode to the original inputs and that encoding the inputs
produces identical bytes. Keep those fixtures unchanged when checking
compatibility with an existing release.
