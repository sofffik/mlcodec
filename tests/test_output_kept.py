"""A failed run must leave a file that was already at the output path unchanged, and no partial file beside it."""
import json, os, struct
import numpy as np
import pytest
import mlcodec
from mlcodec import st


def write(path, a):
    h = json.dumps({"w": {"dtype": "F32", "shape": [a.size], "data_offsets": [0, a.nbytes]}}).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + a.tobytes())


@pytest.fixture
def files(tmp_path):
    r = np.random.default_rng(0); b = r.standard_normal(50000).astype(np.float32)
    write(tmp_path / "base", b); write(tmp_path / "fine", (b * 1.0001).astype(np.float32))
    write(tmp_path / "wrong", r.standard_normal(50000).astype(np.float32))
    st.compress_file(str(tmp_path / "fine"), str(tmp_path / "f.fdlt"), str(tmp_path / "base"))
    return tmp_path


def test_wrong_base_keeps_the_old_output(files):
    old = (files / "fine").read_bytes(); names = sorted(os.listdir(files))
    with pytest.raises(mlcodec.DecodeError):
        st.decompress_file(str(files / "f.fdlt"), str(files / "fine"), str(files / "wrong"))
    assert (files / "fine").read_bytes() == old and sorted(os.listdir(files)) == names


def test_success_replaces_the_old_output(files):
    want = (files / "fine").read_bytes(); (files / "out").write_bytes(b"old")
    assert st.decompress_file(str(files / "f.fdlt"), str(files / "out"), str(files / "base")) == len(want)
    assert (files / "out").read_bytes() == want


def test_failed_compress_keeps_the_old_output(files):
    (files / "bad").write_bytes((files / "fine").read_bytes() + b"tail"); (files / "keep").write_bytes(b"old")
    with pytest.raises(ValueError): st.compress_file(str(files / "bad"), str(files / "keep"))
    assert (files / "keep").read_bytes() == b"old"


def test_stream_keeps_the_old_output(files):
    a = np.arange(30000, dtype=np.float32); (files / "raw").write_bytes(a.tobytes()); (files / "keep").write_bytes(b"old")
    mlcodec.stream_compress(str(files / "raw"), str(files / "s"), "float32", (30000,), block_values=10000)
    d = bytearray((files / "s").read_bytes()); d[-3] ^= 1; (files / "s").write_bytes(d); names = sorted(os.listdir(files))
    with pytest.raises(ValueError):
        mlcodec.stream_decompress(str(files / "s"), str(files / "keep"), "float32", (30000,))
    assert (files / "keep").read_bytes() == b"old" and sorted(os.listdir(files)) == names
