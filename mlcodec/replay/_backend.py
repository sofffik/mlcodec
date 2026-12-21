"""Bindings shared with the full package. Standalone builds embed _tensor here."""
from .. import DecodeError, _MAXBLK, _here, _tensor, as_bf16, compress
from .._tensor import _lib

__all__ = ["DecodeError", "_MAXBLK", "_decompress_numpy", "_here", "as_bf16", "compress"]


def _decompress_numpy(blob, dtype, shape, ref=None, threads=None):
    from .. import THREADS
    return _tensor._decompress_numpy(blob, dtype, shape, ref, threads or THREADS)
