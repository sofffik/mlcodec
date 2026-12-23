# Contributing

## Report a bug

Open [an issue](https://github.com/sofffik/mlcodec/issues/new/choose) with the version (`python -c "import mlcodec; print(mlcodec.__version__)"`),
the operating system, the smallest example that shows the problem, and the whole error message. A restored file with other bytes is always a
bug.

For `gguf-verify`: a `DIFFERS` on a file you trust is worth reporting. Name the quant, the weights and the matrix with their repositories and
commits, and add the JSON report. Read [the usual reasons](docs/gguf/faq.md#gguf-verify-says-differs) first.

## Change the code

Talk about larger changes in an issue first. Contributions can only be accepted from people who agree in writing that the author may
distribute them under this licence and under commercial licences, see [LICENSE.md](LICENSE.md).

## Set up and test

```bash
python -m pip install numpy zstandard gguf        # on Windows also ziglang
python build_lib.py                               # again after every change in src_c
python tests/test_gguf_repo.py                    # each test file is a program
python tests/test_docs.py                         # links, option lists and examples of the GGUF pages
```

A test ends with exit code 0 when it passes. Some are skipped if a package is missing: `torch` for checkpoints, CuPy for the GPU.

A change is ready when:

1. All tests pass.
2. Old files still read. `tests/test_format_frozen.py` holds the frozen format, see [SPEC.md](SPEC.md).
3. A new claim about size or speed has a raw log in `benchmarks/results/`, with the machine and the files.
4. The documentation names what changed, and `CHANGELOG.md` has a line about it.

## Where things are

| Path | Contents |
| --- | --- |
| `mlcodec/` | The Python package |
| `src_c/` | The coders and the quantiser search in C |
| `tests/` | Tests |
| `docs/` | Documentation. `docs/gguf/` is the user guide of the GGUF module |
| `examples/` | Small programs |
| `benchmarks/` | Measurement scripts and raw logs |

Experiments and raw logs are on the `dev` branch, in `research/`.
