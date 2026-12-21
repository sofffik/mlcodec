# Loading MLCVERS1 archives

Loading a large file used to create a Python byte string containing the entire
file, then another for each version. Both reader modes now map the archive
read-only and pass each payload as a borrowed view. Python checks the header,
per-version digests, model layout and tensor sizes. By default the store owns its packed
arrays once loading finishes. You may close or remove the original file
afterward. The optional [mapped mode](archives.md) keeps a private mapping
alive. Keep mapped files immutable until their last views are released.

The optional Rust library validates packed streams. Each 1,024-value block
stores an offset into the next stream. Rust counts overflow codes directly
from each byte using a lookup table, checks each offset against the running
count, and returns the required length of the next stream. The last byte can
be partial. The reader counts only real entries. This uses constant scratch
space per level instead of expanding packed codes for a NumPy scan.

The reader still copies each packed stream into its final host array. Transfers
to GPU memory, decoding buffers and verification can use additional memory.
The optional reader does not change GPU switching.

## Build and use

The normal Python installation needs no Rust toolchain. To enable the native
validator, run these commands in the source checkout with a Rust compiler
supporting edition 2021. They use the standard library only.

```sh
python rust/build.py
cargo test --manifest-path rust/Cargo.toml --offline
python -m pytest -q -rs tests/test_rust_loader.py
```

The build helper writes a shared library next to `mlcodec_loader.py`. For an
installed Python wheel, build to another directory and set
`MLCODEC_VERSIONS_RUST_LIB` to the **absolute file path** printed by the helper.
For example, in a POSIX shell run

```sh
export MLCODEC_VERSIONS_RUST_LIB="$(python rust/build.py --out-dir ./rust/target/native)"
```

Only load native libraries you trust. Work with complete archives on a local
filesystem that supports memory mapping. Keep the input file unchanged while
loading. Writers should publish completed files by atomic replacement. Truncating
a live mapping can crash the process.

```python
from mlcodec_versions import VersionStore

# fresh_base must hold the same parameters used when saving the archive.
store = VersionStore.load(fresh_base, "versions.mlcv", loader="auto")
print(store.loader_backend)
```

| Mode | Behavior |
|---|---|
| `auto` | Selects the configured Rust library or a sidecar beside the module. Uses NumPy when neither is present. |
| `python` | Uses NumPy validation even when a sidecar is installed. |
| `rust` | Requires a working native validator. Raises `VersionError` when the library is unavailable or incompatible. |

A bad explicit path or incompatible library fails in `auto` too. This avoids
silently bypassing a deployment error. The loader never searches the input
file's directory for executable code.

Keep `verify=True` for a round trip through every version after loading.
`verify=False` skips those switches. Both modes check payload bounds and verify the digests and block offsets
of every selected record before decoding. A checksum detects
accidental damage. Use a trusted source for the original model and archive.

## Measure loading

After installing the package and pointing `MLCODEC_VERSIONS_RUST_LIB` at the
compiled sidecar, run `python rust/benchmark.py`. The script builds three synthetic
FP16 versions of one base, writes one local archive and alternates the two readers
after warmup. It reports median end-to-end loading time with one CPU thread.
It excludes optional verification switches by default. Use `--verify` to include
them. This measures warm filesystem reads and setup costs on your machine.
