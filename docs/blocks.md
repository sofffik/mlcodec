# Adaptive blocks for cold versions

An embedding table may contain hundreds of untouched rows, several rows
shared by many fine-tunes and a few rows with unrelated weights. A single
packing policy for the entire table spends space on those untouched rows.
The experimental `BlockArchive` pools the deltas of selected versions in RAM.
It chooses a local width for each block and stores identical blocks once.

Use this when many versions sit idle and only a few need to be served at
a time. Building the archive and restoring versions both take CPU time.
Compare the encoded sizes on your checkpoints before adopting it.

## Try eight versions on CPU

```python
import torch
from mlcodec_versions import VersionStore
from mlcodec_blocks import BlockArchive

def base():
    return torch.nn.Embedding.from_pretrained(
        torch.ones(512, 1024, dtype=torch.float16)
    ).eval()

store = VersionStore(base())
for name in range(8):
    w = store.model.weight.detach().clone()
    w[:4] += name + 1
    w[4:12] *= 2
    store.add(name, {"weight": w})

archive = BlockArchive.from_store(store, max_bytes=8 << 20)
print(archive.summary())
del store  # the archive owns its data

live = archive.restore(base(), names=[0, 7], cache_bytes=128 << 10)
live.use(7, verify=True)
assert torch.equal(live.model.weight, w)
live.use(None, verify=True)
```

`from_store` also accepts `names` to choose the input versions. It reads
the host streams without changing the active version. The archive contains
ordinary deltas and separate copies of changed non-16-bit parameters.
Bring a fresh model with the same base weights, names, shapes and dtypes to
`restore`. Each selected version is repacked into the standard serving
layout. By default the store switches to each version and back to verify
the result. The fresh store starts on the base with no direct shortcuts.
For a persistent file, use `live.save("selected.mlcv")` on this store. The
[standard archive](archives.md) uses its own on-disk encoding.

## Storage calculation

Each version has one four-byte reference per 1,024 deltas, including a
partial final block. Reference zero represents an unchanged block. For a
nonzero block of length $m$, let $e_w$ count the outliers at width $w$.
The encoder chooses the least expensive of the following payloads in bytes.

$$
\min\left(2m,\;\min_{w \in \{1,2,4,8\}}
\left(\left\lceil mw / 8 \right\rceil + 2 e_w\right)\right)
$$

Each narrow encoding uses the regular MLCodec escape code followed by
signed 16-bit literals for the outliers. Every unique nonzero block adds
three header bytes for width and literal count. Sharing requires equal
lengths and exact encoded byte equality. Zero blocks have no pool entry.

`summary()["archive_bytes"]` counts the reference index, block pool, JSON
metadata and changed extra parameters. `source_packed_bytes` counts the
original packed 16-bit streams for the same versions. For a comparison
including extra parameters on both sides, add `extra_bytes` to the source
total. The source figure omits its metadata.

| Synthetic FP16 case | Original packed bytes | Block archive bytes |
|---|---:|---:|
| Eight versions from the example above | 737,280 | 33,809 |
| One version, 512 unique blocks with four different ranges | 761,237 | 495,403 |
| One version, 512 unrelated blocks with uniform random bit patterns | 1,048,576 | 1,052,454 |

The first case has 4,000 zero blocks, 88 repeated nonzero blocks and eight
unique blocks. The second uses 128 blocks each with signed differences
bounded by 1, 7, 127 and 32,767. The third needs 16 bits everywhere and
grows slightly due to the index and metadata. Sizes depend on names and
model layout. These are encoded byte counts. Process RAM also includes
Python objects, the base model, scratch and the active serving streams.

## Limits

- `max_bytes` defaults to 512 MiB and includes the archive's encoded data.
  The four-byte references limit an archive to at most 4,294,967,295 bytes.
  `max_unique_blocks` defaults to 1,048,576 unique nonzero blocks. Exceeding
  either budget raises `VersionError`. Split large collections by name.
- During construction the source store, temporary dictionary of unique
  encoded blocks and output pool can coexist. Allow extra RAM. Setting
  `cache_bytes` on restore limits the serving cache only.
- Keep the archive in the current Python process. This prototype provides no
  file reader for block pools and does not change the MLCVERS1 format.
