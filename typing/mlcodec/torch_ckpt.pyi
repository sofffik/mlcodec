"""PyTorch checkpoints (model + optimizer state + metadata) coded against the previous checkpoint."""
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import Level, StrPath

def torch_save(path: StrPath, obj: Any, prev: Any = None, threads: Optional[int] = None, level: Level = 0,
               fsync: bool = False, allow_pickle: bool = False, predict: bool = True) -> Tuple[int, int]:
    """Save any checkpoint-like object. Returns (file bytes, raw tensor bytes). Metadata is JSON unless
    allow_pickle=True (only for trusted files)."""

def torch_load(path: StrPath, prev: Any = None, threads: Optional[int] = None, allow_pickle: bool = False,
               map_location: Any = None) -> Any:
    """Rebuild the original object, every tensor bit-exact; prev is needed for a file saved against an earlier
    checkpoint. Without map_location, float32 / float16 / integer tensors come back as NumPy arrays (bfloat16 as
    torch tensors); pass map_location="cpu" or a device for PyTorch tensors."""

def list_tensors(path: StrPath) -> List[Dict[str, Any]]: ...

def load_tensor(path: StrPath, name: str, prev: Any = None, threads: Optional[int] = None,
                map_location: Any = None) -> Any:
    """Decode one tensor; reads only that tensor's payload."""

class TorchCheckpointWriter:
    """Each save is coded against the previous one. ref_dir keeps the reference on local disk instead of RAM;
    ref_coded keeps it coded."""
    def __init__(self, threads: Optional[int] = None, level: Level = 0, allow_pickle: bool = False,
                 ref_dir: Optional[StrPath] = None, ref_coded: bool = False, ref_cache: int = 268435456) -> None: ...
    def save(self, path: StrPath, obj: Any, fsync: bool = False) -> Tuple[int, int]: ...
    def reference_bytes(self) -> Tuple[int, int, int]: ...
    def close(self) -> None: ...
