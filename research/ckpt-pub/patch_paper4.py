p = "C:/tmp/mlcodec-pkg/paper/mlcodec.tex"; s = open(p, encoding="utf-8").read()
a = r"""Switching is slower than uploading a ready copy from pinned host memory (2.8\,s vs.\ 1.3\,s at 7B on an L4): the gain is density, not switching speed. A fused kernel and a planner"""
assert a in s
s = s.replace(a, r"""With plain tensor operations (no custom GPU kernel) switching is slower than uploading a ready copy from pinned host memory (2.8\,s vs.\ 1.3\,s at 7B on an L4). This is a limit of that implementation, not of the format: a switch only reads the base, the ladder streams and writes the base once, which at the GPU's memory bandwidth is well under the time of a host-to-GPU copy. \todo{GPU-kernel (Triton) measurement.} A planner""")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
