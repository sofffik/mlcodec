"""GGUF help, optional dependency guidance and a small CLI round trip."""
from pathlib import Path
import sys

import pytest

from mlcodec.__main__ import main


def test_gguf_discovery_without_zstandard(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "zstandard", None)
    with pytest.raises(SystemExit) as status:
        main(["--help"])
    assert status.value.code == 0
    text = capsys.readouterr().out
    assert "mlcodec[gguf]" in text
    for cmd in ("gguf-pack", "gguf-unpack", "gguf-info", "gguf-rank"):
        assert cmd in text
        with pytest.raises(SystemExit) as status:
            main([cmd, "--help"])
        assert status.value.code == 0
        assert "mlcodec " + cmd in capsys.readouterr().out


@pytest.mark.parametrize("cmd", ["gguf-pack", "gguf-unpack"])
def test_missing_zstandard_guidance(cmd, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "zstandard", None)
    with pytest.raises(SystemExit) as status:
        main([cmd, str(tmp_path / "archive.fdlg"), str(tmp_path / "sample")])
    assert "zstandard" in str(status.value)
    assert 'python -m pip install "mlcodec[gguf]"' in str(status.value)


def test_gguf_archive_from_cli(tmp_path, capsys):
    pytest.importorskip("zstandard")
    source = Path(__file__).parent / "data" / "legacy" / "l-f16.gguf"
    archive = tmp_path / "sample.fdlg"
    restored = tmp_path / "restored"
    main(["gguf-pack", str(archive), str(source)])
    capsys.readouterr()
    main(["gguf-info", str(archive)])
    assert source.name in capsys.readouterr().out
    main(["gguf-unpack", str(archive), str(restored)])
    assert (restored / source.name).read_bytes() == source.read_bytes()
