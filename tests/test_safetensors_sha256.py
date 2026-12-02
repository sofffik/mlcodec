"""SHA-256 edge cases for the Safetensors round trip (examples/safetensors_exact.py on top of mlcodec).

Every case writes a .safetensors file by hand (so header padding, key order, metadata and rare dtypes are under the
test's control), packs it, restores it, and requires (1) the restored file's SHA-256 to equal the original's and
(2) every tensor of the unpacked state_dict to hold exactly the original bytes. Damaged tensor data and a wrong base
must raise, never return different data. A damaged Safetensors header is caught only by the SHA-256 sidecar (the
xfail case below records that mlcodec 0.2.11 alone does not catch it).

    python -m pytest tests/test_safetensors_sha256.py -q
"""
import hashlib, json, os, struct, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
mlcodec = pytest.importorskip("mlcodec")
import safetensors_exact as se  # noqa: E402

RNG = np.random.default_rng(20261202)
ITEM = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
        "F8_E4M3": 1, "F8_E5M2": 1}


def write_st(path, tensors, metadata=None, pad=True, key_order=None):
    """tensors: dict name -> (dtype tag, shape, raw bytes). Data laid out in dict order; header keys in key_order."""
    header, off = {}, 0
    for name, (dt, shape, raw) in tensors.items():
        assert len(raw) == ITEM[dt] * int(np.prod(shape, dtype=np.int64)), name
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    if key_order:
        header = {k: header[k] for k in key_order}
    if metadata is not None:
        header = {"__metadata__": metadata, **header}
    hb = json.dumps(header, separators=(",", ":")).encode()
    if pad:
        hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for _, _, raw in tensors.values():
            f.write(raw)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def bf16_like(n, std=0.02):
    """Bit patterns of BF16 values shaped like trained weights (rounded from float32 normals)."""
    u = (RNG.standard_normal(n).astype(np.float32) * std).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def raw_tensor_bytes(t):
    if hasattr(t, "detach"):
        import torch
        return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return np.ascontiguousarray(t).tobytes()


def roundtrip(tmp_path, tensors, base=None, level=0, state_dict=True, **kw):
    src = str(tmp_path / "model.safetensors")
    digest = write_st(src, tensors, **kw)
    r = se.pack(src, str(tmp_path / "model.fdlt"), base=base, level=level)
    assert r["sha256"] == digest
    assert se.verify(r["fdlt"], base=base) == digest
    out = str(tmp_path / "restored.safetensors")
    assert se.unpack(r["fdlt"], out, base=base) == digest
    if state_dict:
        sd = se.unpack_state_dict(r["fdlt"], base=base)
        assert sorted(sd) == sorted(tensors)
        for name, (dt, shape, raw) in tensors.items():
            assert tuple(sd[name].shape) == tuple(shape), name
            assert raw_tensor_bytes(sd[name]) == raw, name
    return r


@pytest.mark.parametrize("n", [1, 7, 8, 9, 1023, 1024, 1025, (1 << 20) + 3])
@pytest.mark.parametrize("dt", ["BF16", "F16", "F32"])
@pytest.mark.parametrize("level", [0, 1])
def test_sizes(tmp_path, n, dt, level):
    if dt == "BF16":
        raw = bf16_like(n)
    else:
        raw = (RNG.standard_normal(n) * 0.02).astype(np.float16 if dt == "F16" else np.float32).tobytes()
    roundtrip(tmp_path, {"w": (dt, (n,), raw)}, level=level)


def test_every_16bit_pattern(tmp_path):
    """All 65536 bit patterns: +-0, subnormals, +-inf, every NaN payload, as BF16 and as F16."""
    allbits = np.arange(1 << 16, dtype="<u2").tobytes()
    roundtrip(tmp_path, {"bf": ("BF16", (256, 256), allbits), "hf": ("F16", (1 << 16,), allbits)})


def test_f32_special_and_random_bits(tmp_path):
    special = np.array([0, 0x80000000, 1, 0x807FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001,
                        0xFFFFFFFF, 0x7F7FFFFF, 0x00800000], dtype="<u4")
    bits = np.concatenate([special, RNG.integers(0, 1 << 32, 200_000, dtype=np.uint64).astype("<u4")])
    roundtrip(tmp_path, {"x": ("F32", (bits.size,), bits.tobytes())})


def test_constant_and_zero_tensors(tmp_path):
    roundtrip(tmp_path, {"zeros": ("BF16", (4096,), bytes(8192)),
                         "ones": ("F32", (64, 64), np.ones(4096, np.float32).tobytes()),
                         "negzero": ("F16", (3,), np.array([-0.0] * 3, np.float16).tobytes())})


def test_empty_scalar_and_raw_dtypes(tmp_path):
    t = {"scalar": ("F32", (), np.float32(3.5).tobytes()),
         "empty": ("BF16", (0,), b""), "empty2d": ("F32", (3, 0), b""),
         "i64": ("I64", (5,), np.arange(5, dtype="<i8").tobytes()),
         "i32": ("I32", (3,), np.array([-1, 0, 7], "<i4").tobytes()),
         "i8": ("I8", (4,), np.array([-128, -1, 0, 127], np.int8).tobytes()),
         "u8": ("U8", (2,), b"\x00\xff"), "mask": ("BOOL", (5,), bytes([1, 0, 1, 1, 0])),
         "f64": ("F64", (2,), np.array([np.pi, -0.0]).tobytes())}
    roundtrip(tmp_path, t)


def test_metadata_padding_and_key_order(tmp_path):
    t = {"b.weight": ("BF16", (300,), bf16_like(300)), "a.weight": ("F32", (5,), np.arange(5, dtype="<f4").tobytes())}
    roundtrip(tmp_path, t, metadata={"format": "pt", "note": "ünïcode ✓"}, key_order=["a.weight", "b.weight"])
    roundtrip(tmp_path, t, pad=False)


def test_no_tensors(tmp_path):
    roundtrip(tmp_path, {}, metadata={"format": "pt"})


def test_fp8_restored_file_is_exact(tmp_path):
    """FP8 tensors pass through raw; the restored file must still be identical."""
    t = {"f8a": ("F8_E4M3", (256,), bytes(range(256))), "f8b": ("F8_E5M2", (256,), bytes(range(255, -1, -1)))}
    roundtrip(tmp_path, t, state_dict=False)


@pytest.mark.xfail(strict=True, raises=KeyError, reason="mlcodec 0.2.11 load_file has no mapping for F8_* dtypes")
def test_fp8_state_dict(tmp_path):
    roundtrip(tmp_path, {"f8": ("F8_E4M3", (16,), bytes(range(16)))})


def test_finetune_against_base(tmp_path):
    n = 70_000
    base_bits = np.frombuffer(bf16_like(n), "<u2")
    fine_bits = base_bits.copy(); idx = RNG.choice(n, n // 10, replace=False); fine_bits[idx] += 1
    base = str(tmp_path / "base.safetensors")
    write_st(base, {"same": ("BF16", (n,), base_bits.tobytes()), "moved": ("BF16", (n,), base_bits.tobytes()),
                    "reshaped": ("BF16", (n,), base_bits.tobytes()),
                    "cast": ("BF16", (n,), base_bits.tobytes())})
    f32 = (base_bits.astype(np.uint32) << 16).view(np.float32) * np.float32(1.0001)
    t = {"same": ("BF16", (n,), base_bits.tobytes()), "moved": ("BF16", (n,), fine_bits.tobytes()),
         "reshaped": ("BF16", (n // 2, 2), fine_bits.tobytes()),           # shape differs: coded alone
         "cast": ("F32", (n,), f32.astype("<f4").tobytes()),               # base holds it as BF16: coded against a cast
         "new": ("F16", (100,), np.arange(100, dtype=np.float16).tobytes())}  # not in the base
    alone = roundtrip(tmp_path, t)["coded_bytes"]
    against = roundtrip(tmp_path, t, base=base)["coded_bytes"]
    assert against < alone


def test_wrong_or_missing_base_never_returns_data(tmp_path):
    n = 50_000
    base_bits = bf16_like(n); fine = np.frombuffer(base_bits, "<u2") + np.uint16(1)
    base, other = str(tmp_path / "base.safetensors"), str(tmp_path / "other.safetensors")
    write_st(base, {"w": ("BF16", (n,), base_bits)}); write_st(other, {"w": ("BF16", (n,), bf16_like(n))})
    src = str(tmp_path / "fine.safetensors"); write_st(src, {"w": ("BF16", (n,), fine.tobytes())})
    r = se.pack(src, str(tmp_path / "fine.fdlt"), base=base)
    with pytest.raises(ValueError):          # mlcodec.DecodeError is a ValueError
        se.verify(r["fdlt"], base=other)
    with pytest.raises(ValueError):
        se.verify(r["fdlt"], base=None)


@pytest.mark.parametrize("where", [0.3, 0.5, 0.7])
def test_damaged_file_is_caught(tmp_path, where):
    n = 300_000
    src = str(tmp_path / "m.safetensors")
    write_st(src, {"w": ("BF16", (n,), bf16_like(n)), "ids": ("I64", (1000,), np.arange(1000, dtype="<i8").tobytes())})
    r = se.pack(src, str(tmp_path / "m.fdlt"))
    blob = bytearray(open(r["fdlt"], "rb").read())
    blob[int(len(blob) * where)] ^= 0x10                                    # inside the coded payload
    open(r["fdlt"], "wb").write(bytes(blob))
    with pytest.raises(Exception):
        se.verify(r["fdlt"])


def _pack_and_damage_header(tmp_path):
    """A byte flipped inside the stored Safetensors header (a metadata value), which no block checksum covers."""
    n = 4096
    src = str(tmp_path / "h.safetensors")
    write_st(src, {"w": ("BF16", (n,), bf16_like(n))}, metadata={"format": "pt", "note": "abcdefghij"})
    r = se.pack(src, str(tmp_path / "h.fdlt"))
    blob = bytearray(open(r["fdlt"], "rb").read())
    blob[blob.index(b"abcdefghij")] ^= 0x01
    open(r["fdlt"], "wb").write(bytes(blob))
    return r


def test_header_damage_is_caught_by_sidecar(tmp_path):
    r = _pack_and_damage_header(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        se.verify(r["fdlt"])


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="mlcodec 0.2.11: the stored Safetensors header has no checksum; a damaged header byte "
                          "gives a different file without an error")
def test_header_damage_is_caught_by_mlcodec_alone(tmp_path):
    r = _pack_and_damage_header(tmp_path)
    try:
        mlcodec.decompress_file(r["fdlt"], str(tmp_path / "out.safetensors"))
    except ValueError:
        return
    raise AssertionError("damaged header decoded without an error")


def test_sidecar_mismatch_is_reported(tmp_path):
    src = str(tmp_path / "m.safetensors"); write_st(src, {"w": ("BF16", (10,), bf16_like(10))})
    r = se.pack(src, str(tmp_path / "m.fdlt"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        se.verify(r["fdlt"], want="0" * 64)
