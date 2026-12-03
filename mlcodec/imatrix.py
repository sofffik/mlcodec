"""Reader of llama.cpp importance-matrix files in the legacy binary format (`imatrix.dat`, `*.imatrix`):
int32 entries; for each: int32 name length, name, int32 calls, int32 values, float32 sums of squared activations.
The quantiser uses sum / calls, one number for each input column of the tensor (ggml-quants.c, quantize_row_*_impl).
The GGUF repo mode keeps the file inside the container and predicts the block law of an importance-matrix quant with
these weights (`gguf_repo.pack(..., imatrix=path)`)."""
import struct
import numpy as np


def parse(b):
    """bytes -> {tensor name: float32 array, one importance value a column}; None when the bytes are not such a file"""
    try:
        n = struct.unpack_from("<i", b, 0)[0]; o = 4
        if not 0 < n < 1 << 20: return None
        out = {}
        for _ in range(n):
            ln = struct.unpack_from("<i", b, o)[0]; o += 4
            if not 0 < ln < 4096 or o + ln > len(b): return None
            name = bytes(b[o:o + ln]).decode("utf-8"); o += ln
            ncall, nval = struct.unpack_from("<ii", b, o); o += 8
            if nval < 0 or o + 4 * nval > len(b): return None
            v = np.frombuffer(b, "<f4", nval, o).astype(np.float32); o += 4 * nval
            out[name] = v / np.float32(ncall) if ncall > 0 else v       # the quantiser's own division, in float32
        return out
    except (struct.error, UnicodeDecodeError):
        return None
