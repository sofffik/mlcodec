# GGUF repository compression

**Experimental.** Store related GGUF quantizations of one model together. The decoder can reproduce quantizer decisions and apply saved corrections. Packing and rebuilding may take considerable CPU time. Start with a small repository and time both directions.

## Install one of these configurations

- **Published 0.2.12** — `python -m pip install "mlcodec[bench]==0.2.12"` installs the required `zstandard` dependency.
- **From this checkout** — `python -m pip install ".[gguf]"` from the project root. The new extra belongs to this checkout.

Use a fresh virtual environment with a C compiler on Linux or macOS. The Windows source build uses Zig. Basic pack and unpack use the bundled GGUF parser and native library. Some optional helpers and test fixtures also use the separate Python package `gguf`. See [commercial terms](../COMMERCIAL.md).

## Make a self-contained archive

Run these commands outside the source tree, beside two related files with distinct basenames. Use new output paths.

```bash
mlcodec gguf-pack family.fdlg model-Q4.gguf model-Q8.gguf
mlcodec gguf-info family.fdlg
mlcodec gguf-unpack family.fdlg restored
```

`gguf-info` lists the files stored in the archive. Unpacking verifies each requested file against its original SHA-256. To rebuild just one file, run `mlcodec gguf-unpack family.fdlg selected --name model-Q4.gguf`. Keep enough scratch space for any files needed to rebuild it.

## Reuse weights already available to the reader

```bash
mlcodec gguf-pack shared.fdlg model-Q4.gguf model-Q8.gguf --external base.gguf
mlcodec gguf-info shared.fdlg
mlcodec gguf-unpack shared.fdlg recovered --external base.gguf --check-external first
```

Check the **needs** lines before moving an archive. Every listed external file must remain available with the expected bytes. `--check-external first` verifies the references before reconstruction. Keep their original names, content digests and revisions in a manifest.

## Report comparable results

- **Independent archive** — count every stored file. Include any float source and importance matrix required for a full restore.
- **Additional storage** — when the recipient already has a reference, report the archive size and the size of excluded inputs separately.
- **Recovery** — report the exact file set, peak scratch space and elapsed time for one requested file and for the whole family.

The [published GGUF examples](https://github.com/sofffik/mlcodec/blob/v0.2.12/README.md#5-gguf-repositories) include a 14.6% figure for 11 repositories with external float weights. It describes the additional archive bytes and excludes those weights. For a new deployment measure the independent archive first.

See [command syntax](API.md#12-command-line) and [benchmark notes](../benchmarks/README.md).
