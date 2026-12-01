"""A reference of another float type. Round 36: a float16 fine-tune of a bfloat16 base could not be coded against the
base as stored (84.85% alone, 19.3% once both were in one type), and a float32 fine-tune needed the caller to widen
the base. The three container formats now convert the reference to the tensor's type themselves and record the
reference's type in the footer (`ref_cast`), so the reader does the same conversion."""
R = "C:/tmp/mlcodec-pkg/"
def patch(path, pairs):
    s = open(R + path, encoding="utf-8").read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, s.count(a), a[:80]); s = s.replace(a, b)
    open(R + path, "w", encoding="utf-8", newline="\n").write(s)

patch("mlcodec/__init__.py", [
("def _np_dtype(dtype): return np.dtype(\"int16\") if dtype == \"bfloat16\" else np.dtype(dtype)\n",
'''def _np_dtype(dtype): return np.dtype("int16") if dtype == "bfloat16" else np.dtype(dtype)

def _cast_bits(u, src, dst):
    """Bit patterns (uint16 / uint32) of a float tensor of type `src`, converted to type `dst`: float32, float16 or
    bfloat16. Used for references only: a tensor is coded against an earlier version stored in another float type.
    Widening is exact; narrowing rounds to nearest, ties to even, by IEEE conversion (float16) or by integer arithmetic
    on the bits (bfloat16), so every machine gets the same reference."""
    if src == dst: return u
    flat = np.ascontiguousarray(u).reshape(-1); out = np.empty(flat.size, np.uint16 if _W[dst] == 16 else np.uint32)
    for i in range(0, flat.size, 1 << 22):
        x = flat[i:i + (1 << 22)]
        f = x.view(np.float32) if src == "float32" else x.view(np.float16).astype(np.float32) if src == "float16" else (x.astype(np.uint32) << 16).view(np.float32)
        if dst == "float32": o = f.view(np.uint32)
        elif dst == "float16":
            with np.errstate(over="ignore", invalid="ignore"): o = f.astype(np.float16).view(np.uint16)
        else:
            b = f.view(np.uint32).astype(np.uint64)
            o = np.where((b & 0x7F800000) == 0x7F800000, b >> 16, (b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)   # infinities and NaNs keep their top half
        out[i:i + x.size] = o
    return out.reshape(u.shape)

def _cast_ref(r, src, dst):
    """A reference array of float type `src` as an array laid out like type `dst` (see _cast_bits)."""
    u = np.ascontiguousarray(r).view(np.uint16 if _W[src] == 16 else np.uint32)
    return _cast_bits(u, src, dst).view(_np_dtype(dst))
'''),
("                if rdt == dt and r.shape == a.shape: ref = r\n",
 "                if rdt == dt and r.shape == a.shape: ref = r\n"
 "                elif rdt in _W and r.shape == a.shape: ref = _cast_ref(r, rdt, dt); e[\"ref_cast\"] = rdt     # a reference of another float type\n"),
("                    ref, rdt = _as_numpy(prev[e[\"name\"]])\n                    if rdt != dt or ref.shape != shape:\n                        raise ValueError(\"wrong prev tensor %s: expected %s %s\" % (e[\"name\"], dt, shape))\n",
 "                    ref, rdt = _as_numpy(prev[e[\"name\"]]); want = e.get(\"ref_cast\", dt)\n"
 "                    if rdt != want or want not in _W or ref.shape != shape:\n"
 "                        raise ValueError(\"wrong prev tensor %s: expected %s %s\" % (e[\"name\"], want, shape))\n"
 "                    if want != dt: ref = _cast_ref(ref, want, dt)\n"),
])

patch("mlcodec/torch_ckpt.py", [
("from . import (Bf16Array, THREADS, _SMALL, _W, _as_numpy, _check_blob, _lib,", "from . import (Bf16Array, THREADS, _SMALL, _W, _as_numpy, _cast_ref, _check_blob, _lib,"),
("        if rdt == dt and r.shape == a.shape:\n            ref = _contig(r)\n",
 "        if rdt == dt and r.shape == a.shape:\n            ref = _contig(r)\n"
 "        elif rdt in _W and r.shape == a.shape:         # a reference of another float type: converted, and its type recorded\n"
 "            ref = _contig(_cast_ref(_contig(r), rdt, dt))\n"
 "            info[\"ref_cast\"] = rdt\n"),
("    r, rdt = _as_numpy(prev_tensors[m[\"id\"]])\n    if rdt != m[\"dtype\"] or list(r.shape) != m[\"shape\"]:\n        raise ValueError(\"wrong prev tensor %s: expected %s %s\" % (m[\"id\"], m[\"dtype\"], m[\"shape\"]))\n",
 "    r, rdt = _as_numpy(prev_tensors[m[\"id\"]])\n    want = m.get(\"ref_cast\", m[\"dtype\"])\n"
 "    if rdt != want or want not in _W or list(r.shape) != m[\"shape\"]:\n        raise ValueError(\"wrong prev tensor %s: expected %s %s\" % (m[\"id\"], want, m[\"shape\"]))\n"),
("    r = _contig(r)\n    pred = m.get(\"pred\")\n", "    r = _contig(r)\n    if want != m[\"dtype\"]:\n        r = _contig(_cast_ref(r, want, m[\"dtype\"]))\n    pred = m.get(\"pred\")\n"),
])

patch("mlcodec/st.py", [
("            if bh is not None and name in bh and bh[name][\"dtype\"] == v[\"dtype\"] and bh[name][\"shape\"] == v[\"shape\"]:\n                ba, be = bh[name][\"data_offsets\"]; ref = np.ascontiguousarray(np.frombuffer(bmm, np.uint8, be - ba, ba + bd0).view(vt))\n",
 "            if bh is not None and name in bh and bh[name][\"dtype\"] == v[\"dtype\"] and bh[name][\"shape\"] == v[\"shape\"]:\n                ba, be = bh[name][\"data_offsets\"]; ref = np.ascontiguousarray(np.frombuffer(bmm, np.uint8, be - ba, ba + bd0).view(vt))\n"
 "            elif bh is not None and name in bh and bh[name][\"dtype\"] in _DT and bh[name][\"shape\"] == v[\"shape\"]:      # the base holds this tensor in another float type\n"
 "                from . import _cast_bits\n"
 "                bdt, bwb = _DT[bh[name][\"dtype\"]]; ba, be = bh[name][\"data_offsets\"]\n"
 "                ref = np.ascontiguousarray(_cast_bits(np.ascontiguousarray(np.frombuffer(bmm, np.uint8, be - ba, ba + bd0).view(\"<u2\" if bwb == 2 else \"<u4\")), bdt, dt)); t[\"ref_cast\"] = bh[name][\"dtype\"]\n"),
("                ba, be = bh[t[\"name\"]][\"data_offsets\"]; ref = np.ascontiguousarray(np.frombuffer(bmm, np.uint8, be - ba, ba + bd0))\n            hv = h[t[\"name\"]]\n",
 "                ba, be = bh[t[\"name\"]][\"data_offsets\"]; ref = np.ascontiguousarray(np.frombuffer(bmm, np.uint8, be - ba, ba + bd0))\n"
 "                if t.get(\"ref_cast\"):                          # the base holds this tensor in another float type\n"
 "                    from . import _cast_bits\n"
 "                    if bh[t[\"name\"]][\"dtype\"] != t[\"ref_cast\"] or t[\"ref_cast\"] not in _DT or h[t[\"name\"]][\"dtype\"] not in _DT or ref.nbytes % _DT[t[\"ref_cast\"]][1]:\n"
 "                        raise ValueError(\"the base model holds tensor %s in another type than this file was compressed against\" % t[\"name\"])\n"
 "                    ref = np.ascontiguousarray(_cast_bits(ref.view(\"<u2\" if _DT[t[\"ref_cast\"]][1] == 2 else \"<u4\"), _DT[t[\"ref_cast\"]][0], _DT[h[t[\"name\"]][\"dtype\"]][0])).view(np.uint8)\n"
 "            hv = h[t[\"name\"]]\n"),
])
print("patched")
