"""Safetensors files <-> mlcodec .fdlt files, optionally coded against a base model's Safetensors file.

decompress_file() restores the original file byte for byte (same SHA-256). F32, F16 and BF16 tensors are coded;
all other dtypes (integers, BOOL, F64, FP8) are stored as they are."""
from typing import Any, Dict, Optional, Tuple

from . import Level, StrPath

MAGIC: bytes

def compress_file(src: StrPath, dst: StrPath, base: Optional[StrPath] = None, threads: Optional[int] = None,
                  level: Level = 0) -> Tuple[int, int]:
    """Returns (compressed bytes, original bytes)."""

def decompress_file(src: StrPath, dst: StrPath, base: Optional[StrPath] = None, threads: Optional[int] = None) -> int:
    """Writes the original Safetensors file back, byte for byte; returns its size."""

def load_file(src: StrPath, base: Optional[StrPath] = None, threads: Optional[int] = None) -> Dict[str, Any]:
    """dict name -> torch tensor (numpy arrays without torch), like safetensors.torch.load_file.
    0.2.11: raises KeyError for FP8 (F8_E4M3 / F8_E5M2) tensors; decompress_file handles them."""

def sha256(path: StrPath) -> str: ...
