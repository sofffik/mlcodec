# Scientific data and numerical arrays

Many instruments measure whole counts, then export floating-point values in physical units. MLCodec looks for that grid and stores corrections when needed to recover the original bits. No rounding tolerance is required from the reader.

## Try a calibrated measurement

Install `python -m pip install mlcodec` in a fresh environment with a supported C compiler. Run this script outside the source tree. It builds a small synthetic series in metres from integer millimetres.

```python
import numpy as np
from mlcodec import rules

x = np.arange(4096, dtype=np.float32).reshape(64, 64) / np.float32(1000)
print(rules.explain(x))
packed = rules.encode(x)
y = rules.decode(packed)
assert (y.dtype, y.shape) == (x.dtype, x.shape)
assert y.tobytes() == x.tobytes()
print("Original bytes", x.nbytes, "encoded bytes", len(packed))
```

`explain` describes a candidate rule. Measure the encoded bytes to evaluate the method on real input. Noisy values can erase the storage benefit.

## Match the array layout to the measurement

| Input | Encode and restore | What matters |
|---|---|---|
| One float32 or float64 array | `rules.encode` and `rules.decode` | Keep the original precision. |
| Independent fields or channels | `rules.encode_each` and `rules.decode_each` | Each slice on axis 0 gets its own rule. Transpose a time-by-channel array before encoding. |
| Monitoring rates | `rules.encode_table` and `rules.decode_table` | Use a float64 matrix with a row per time point and a column per metric. |
| Integer samples or Boolean masks | `ints.encode` and `ints.decode` | Save the original dtype and shape with the compressed bytes. |

```python
import numpy as np
from mlcodec import ints

counts = np.arange(4096, dtype=np.int32).reshape(64, 64)
stream = ints.encode(counts)
restored = ints.decode(stream, counts.dtype, counts.shape)
assert restored.tobytes() == counts.tobytes()
```

Preserve units, timestamps, dimension labels and calibration metadata separately. For large archives, benchmark one field at a time and a second layout that supports the access pattern used in production. Verify the whole array after restoring its original axis order.

See [robot trajectories](robotics.md), [weather and astronomy results](HIDDEN_WHOLE_NUMBERS.md), the [API](API.md#9-mlcodecrules) and [commercial terms](../COMMERCIAL.md).
