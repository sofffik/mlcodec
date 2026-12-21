# Saving and loading many versions

A service with 100 fine-tunes might only need three for a given worker.
Starting in 0.3.0, the writer sends packed data to disk in chunks. The
loader can select versions by name, keep their data backed by the file,
and restore direct pairs without recomputing differences.

Run [the complete example](../examples/many_versions.py) on CPU with
`python examples/many_versions.py` after installing the package. It creates
100 synthetic versions, selects three, verifies a stored pair and compares
six individual requests with three grouped batches. Both routes must return
the same results in the same order.

## Build an archive

```python
# store already contains versions "sales", "returns" and others.
store.add_pair("sales", "returns")
store.use(None)
store.save("shops.mlcv", include_pairs=True, sparse_file=True)
```

The writer reserves space for the header, writes each payload once and
updates its digest incrementally. It fills the header, flushes and syncs a
temporary file in the destination directory, then replaces the destination.
A failed write or sync leaves the previous file in place. Allow enough free
space for the old and new files at the same time. Save only on the original
base while no one else is modifying the store.

| Setting | Effect |
|---|---|
| Defaults | Keeps the original MLCVERS1 byte layout. Save the base checkpoint separately. |
| `include_pairs=True` | Appends direct streams with endpoints and the exclusive or shared policy. Use a 0.3.0 or newer reader. Older readers may reject trailing pair data. |
| `sparse_file=True` | Seeks over long zero ranges. The logical bytes and digests are identical. Disk savings depend on the filesystem, data distribution and how the archive is copied. |

Cache contents, active weights, counters and CPU or GPU block indices are
runtime state. Starting with 0.4.0, `VersionStore.load(..., sparse="auto")`
rebuilds CPU ranges for suitable single-level pairs while checking the
pair. With `verify=False`, it still scans the selected pair in chunks to
identify changed blocks. Set `sparse=False` to skip this analysis or
`sparse=True` to request the [optional device index](cache.md#skip-unchanged-blocks).
The file format is unchanged.
An exclusive pair starts inactive. Call `prepare_pair` to stage it.

In a separate filesystem test, eight synthetic partial fine-tunes each
changed a 65,536-value head on a model with 12,582,912 frozen values.
Both archives contained exactly 13,882,018 logical bytes. The filesystem
reported 13,885,440 bytes allocated for the regular file and 1,339,392 for
the sparse one. Dense streams may save no disk space.

## Load what a worker needs

```python
from mlcodec_versions import VersionStore

host = VersionStore.load(
    fresh_cpu_base, "shops.mlcv",
    names=["sales", "returns"], mapped=True, cache_bytes=512 << 20,
)
print(host.pair_info())
host.prepare_pair("sales", "returns")
# Optional on a CUDA worker
device_store = host.copy_to("cuda")
```

- `names=None` selects all versions. An iterable selects those versions in
  archive order. A pair loads only when both names are selected. An empty
  iterable selects only the base. Unknown names raise `VersionError`.
- The loader checks the directory and payload bounds. It checks digests and
  block offsets for selected payloads. It skips unselected payload contents.
  Use the default selection for a complete archive check.
- With `verify=True`, the default, the loader also checks each selected
  version on the working model and compares each stored pair to its two
  endpoint deltas in the host's ordered integer representation.
- By default the store owns its packed arrays and closes the file mapping
  before returning. With `mapped=True`, a private mapping backs the arrays.
  Keep the original file immutable for the entire lifetime of every store,
  copy and tensor referencing the map. In-place truncation can crash a
  process. The last live view releases the mapping.
- Mapped data still uses the OS page cache. Checksums touch selected data at
  load time. Changed higher-precision parameters are copied separately.
  `cache_bytes` limits resident packed streams. It cannot cap process RAM,
  mapping size, decoded scratch space or model activations.

## Measured on CPU

Each run used synthetic FP16 deltas on 2,097,152 parameters with one CPU
thread. The 0.2.2 and 0.3.0 default writers produced byte-identical files.
The table shows the peak additional allocations tracked by Python
`tracemalloc` during each operation in MiB. It excludes mapped pages and
native allocations outside the tracer. Measure total process memory separately.

| Versions | Archive | Save 0.2.2 | Save 0.3.0 | Load 0.3.0, copied | Load 0.3.0, mapped | Load one, mapped |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 64.26 | 66.31 | 0.49 | 64.42 | 0.13 | 0.06 |
| 100 | 200.80 | 202.92 | 0.49 | 201.09 | 0.31 | 0.14 |

See [the recorded measurements](archive-cpu.json). Run the following
script against each installed release with the same Python, PyTorch and
NumPy environment. The optional Rust validator was enabled for both runs.
Loading skips verification switches inside the measurement. The script
checks the final version against its source after the measurement.

```sh
python benchmarks/archive.py --versions 32
python benchmarks/archive.py --versions 100
```

The optional [large index check](../benchmarks/large_indices.py) reserves
anonymous address space on 64-bit Linux. It applies and undoes selected
blocks across the 32-bit index boundaries for logical lengths of one,
three and seven billion values. It touches only a few pages and makes no
claim about loading such models, actual memory requirements or throughput.
