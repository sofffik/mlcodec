"""Selective archive loads must skip unselected bytes and never create dangling shortcuts."""
import pytest
import torch

from mlcodec_versions import VersionError, VersionStore


def model():
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.ones(5501, dtype=torch.bfloat16))
    return m.eval()


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "selected.mlcv"
    store = VersionStore(model())
    for name, value in [(1, 2), ("two", 3), ("cold", 4)]:
        store.add(name, {"w": torch.full_like(store.model.w, value)})
    store.add_pair(1, "two")
    store.add_pair("cold", "two")
    store.save(path, include_pairs=True)
    return path


@pytest.mark.parametrize("mapped", [False, True])
def test_load_requested_endpoints_only(archive, monkeypatch, mapped):
    seen = []
    parse = VersionStore._parse

    def track(self, record, payload, **kwargs):
        seen.append(record.get("name", record.get("path")))
        return parse(self, record, payload, **kwargs)

    monkeypatch.setattr(VersionStore, "_parse", track)
    s = VersionStore.load(model(), archive, names=iter(["two", 1, 1]), mapped=mapped)
    assert seen == [1, "two", [1, "two"]]
    assert set(s.versions) == {1, "two"}
    assert [p["path"] for p in s.pair_info()] == [(1, "two")]
    s.prepare_pair(1, "two")
    s.use("two", verify=True)
    assert (s.model.w == 3).all()
    with pytest.raises(VersionError):
        s.use("cold")
    assert s.current == "two"
    assert VersionStore.load(model(), archive, names=[]).versions == {}


@pytest.mark.parametrize("bad", ["cold", [None], ["unknown"], [float("nan")], 1, [[]]])
def test_invalid_selection(archive, bad):
    with pytest.raises(VersionError):
        VersionStore.load(model(), archive, names=bad)


def test_checks_apply_to_selected_payloads_only(archive):
    raw = bytearray(archive.read_bytes())
    raw[-1] ^= 1  # last pair has one unselected endpoint
    archive.write_bytes(raw)
    loaded = VersionStore.load(model(), archive, names=[1, "two"], mapped=True)
    assert len(loaded.pair_info()) == 1
    with pytest.raises(VersionError, match="checksum"):
        VersionStore.load(model(), archive, names=["cold", "two"], verify=False)
