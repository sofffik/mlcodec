"""Type stubs for mlcodec 0.2.12: lossless codec for machine-learning tensors.

Float tensors (float32, float16, BF16 / bfloat16) are coded; every other dtype is stored as it is. Every decode is
bit-exact. Safetensors files: see mlcodec.st. PyTorch checkpoints: see mlcodec.torch_ckpt.
Copyright (c) 2026 Sofia Budman."""
from os import PathLike
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import hooks as hooks, integrations as integrations, st as st, torch_ckpt as torch_ckpt
from .hooks import (
    HuggingFaceMLCodecCallback as HuggingFaceMLCodecCallback,
    LightningMLCodecCallback as LightningMLCodecCallback,
    load_deepspeed_resharded_model as load_deepspeed_resharded_model,
    load_fsdp_model as load_fsdp_model,
    load_resharded_state as load_resharded_state,
    save_deepspeed_resharded_model as save_deepspeed_resharded_model,
    save_fsdp_model as save_fsdp_model,
    save_resharded_state as save_resharded_state,
)
from .integrations import (
    compress_checkpoint_dir as compress_checkpoint_dir,
    decompress_checkpoint_dir as decompress_checkpoint_dir,
    load_lightning_checkpoint as load_lightning_checkpoint,
    load_pretrained as load_pretrained,
    load_safetensors_model as load_safetensors_model,
    save_lightning_checkpoint as save_lightning_checkpoint,
    save_pretrained as save_pretrained,
    save_safetensors_model as save_safetensors_model,
)
from .st import compress_file as compress_file, decompress_file as decompress_file, load_file as load_file
from .torch_ckpt import (
    TorchCheckpointWriter as TorchCheckpointWriter,
    list_tensors as list_tensors,
    load_tensor as load_tensor,
    torch_load as torch_load,
    torch_save as torch_save,
)

__version__: str
FORMAT_VERSION: int
FORMAT_PARTS: Dict[str, int]
THREADS: int
MAGIC: bytes

StrPath = Union[str, PathLike[str]]
Tensor = Any
"""A numpy.ndarray, a Bf16Array, or a torch.Tensor (any device; it is copied to the CPU)."""
FloatDType = Literal["float32", "float16", "bfloat16"]
Level = Union[Literal[0, 1, 2], str]
"""0 = fast (default), 1 = compact (smallest, rANS), 2 = turbo (16-bit only), or "auto", "auto:<storage MB/s>",
"auto:<storage MB/s>:<decode threads>" (per block of 2**20 values, whichever loads faster)."""

class DecodeError(ValueError):
    """The coded data is damaged, or (for delta data) the reference is not the tensor it was saved against."""

class Bf16Array(np.ndarray[Any, np.dtype[np.int16]]):
    """BF16 values held as a numpy int16 array (numpy has no bfloat16); make one with as_bf16()."""

def as_bf16(a: Any) -> Bf16Array:
    """View int16 / uint16 bit patterns as BF16 values for compress()."""

def compress(a: Tensor, ref: Optional[Tensor] = None, threads: Optional[int] = None, level: Level = 0) -> bytes:
    """One float32 / float16 / BF16 tensor -> bytes. ref: an earlier version of the same tensor (same dtype and
    shape), e.g. the previous checkpoint or the base model of a fine-tune."""

def decompress(blob: Union[bytes, bytearray, memoryview, np.ndarray[Any, Any]],dtype: Union[str, Any],
               shape: Sequence[int], ref: Optional[Tensor] = None, threads: Optional[int] = None) -> Any:
    """bytes -> the exact tensor. numpy array for float32 / float16; torch.bfloat16 tensor for BF16 when torch is
    installed, else a Bf16Array. Raises DecodeError on damaged data or a wrong reference."""

def trim() -> None:
    """Release the codec's cached working memory."""

def save_state(path: StrPath, state: Mapping[str, Tensor], prev: Optional[Mapping[str, Tensor]] = None,
               threads: Optional[int] = None, level: Level = 0, fsync: bool = False) -> Tuple[int, int]:
    """Write a dict of tensors (.fdls). Returns (file bytes, raw bytes)."""

def load_state(path: StrPath, prev: Optional[Mapping[str, Tensor]] = None,
               threads: Optional[int] = None) -> Dict[str, Any]:
    """Read a .fdls file; prev is required for a file saved against a previous state."""

class CheckpointWriter:
    """Keeps the last saved state in memory; each save is coded as a change against it."""
    prev: Optional[Dict[str, Any]]
    threads: Optional[int]
    level: Level
    def __init__(self, threads: Optional[int] = None, level: Level = 0) -> None: ...
    def save(self, path: StrPath, state: Mapping[str, Tensor], fsync: bool = False) -> Tuple[int, int]: ...

def stream_compress(src: StrPath, dst: StrPath, dtype: FloatDType, shape: Sequence[int], ref: Optional[StrPath] = None,
                    level: Literal[0, 1, 2] = 0, block_values: int = 1048576) -> Tuple[int, int]:
    """Raw tensor file -> FDL4STRM file, one block in memory at a time. Returns (coded bytes, raw bytes)."""

def stream_decompress(src: StrPath, dst: StrPath, dtype: FloatDType, shape: Sequence[int],
                      ref: Optional[StrPath] = None) -> Tuple[int, int]:
    """FDL4STRM file -> raw tensor file. Returns (raw bytes, coded bytes)."""

def stream_info(path: StrPath) -> Dict[str, Any]: ...
