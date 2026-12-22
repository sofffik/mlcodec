"""Minimal NVRTC + CUDA driver binding through ctypes, on PyTorch's context and stream. No extra packages."""
import ctypes as C, glob, os, sys
from pathlib import Path
import torch

HERE = Path(__file__).parent

def _nvrtc():
    t = Path(torch.__file__).parent
    pats = [str(t / "lib" / "nvrtc64_*.dll")] if os.name == "nt" else [
        str(t.parent / "nvidia" / "**" / "libnvrtc.so.*"), str(t / "lib" / "libnvrtc*"), "/usr/local/cuda*/lib64/libnvrtc.so.*"]
    for p in pats:
        for f in sorted(glob.glob(p, recursive=True)):
            if "builtins" not in f:
                try: return C.CDLL(f)
                except OSError: pass
    raise OSError("NVRTC not found")

class Kernels:
    def __init__(self, source="kernels.cu"):
        torch.cuda.init(); torch.zeros(1, device="cuda")
        self.cu = C.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1"); rt = _nvrtc()
        prog = C.c_void_p()
        def ok(r, what):
            if r: raise RuntimeError("%s failed: %d" % (what, r))
        ok(rt.nvrtcCreateProgram(C.byref(prog), (HERE / source).read_bytes(), b"k.cu", 0, None, None), "nvrtcCreateProgram")
        opts = [b"--gpu-architecture=compute_%d%d" % torch.cuda.get_device_capability(), b"-fmad=false", b"--prec-div=true", b"--prec-sqrt=true", b"--ftz=false", b"-I" + str(HERE).encode()]
        r = rt.nvrtcCompileProgram(prog, len(opts), (C.c_char_p * len(opts))(*opts))
        if r:
            n = C.c_size_t(); rt.nvrtcGetProgramLogSize(prog, C.byref(n)); b = C.create_string_buffer(n.value); rt.nvrtcGetProgramLog(prog, b)
            raise RuntimeError(b.value.decode())
        n = C.c_size_t(); ok(rt.nvrtcGetPTXSize(prog, C.byref(n)), "ptx size"); self.ptx = C.create_string_buffer(n.value)
        ok(rt.nvrtcGetPTX(prog, self.ptx), "ptx")
        mod = C.c_void_p(); ok(self.cu.cuModuleLoadData(C.byref(mod), self.ptx), "cuModuleLoadData")
        self.f = {}
        for name in ("check", "hash", "measure", "encode", "apply"):
            f = C.c_void_p(); ok(self.cu.cuModuleGetFunction(C.byref(f), mod, name.encode()), name); self.f[name] = f

    def __call__(self, name, threads, *args, block=256):
        """Arguments: tensors as pointers, ("i"|"f"|"d"|"q", value) otherwise."""
        kinds = {"i": C.c_int, "f": C.c_float, "d": C.c_double, "q": C.c_longlong}
        vals = [C.c_void_p(a.data_ptr()) if torch.is_tensor(a) else C.c_void_p(0) if a is None else kinds[a[0]](a[1]) for a in args]
        ptrs = (C.c_void_p * len(vals))(*[C.cast(C.pointer(v), C.c_void_p) for v in vals])
        grid = max(1, (threads + block - 1) // block)
        r = self.cu.cuLaunchKernel(self.f[name], grid, 1, 1, block, 1, 1, 0, C.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None)
        if r: raise RuntimeError("cuLaunchKernel %s: %d" % (name, r))
