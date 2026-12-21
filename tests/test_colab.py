"""Exercise the Colab bootstrap without a network, GPU or environment creation."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_colab_uses_runtime_python(tmp_path, monkeypatch):
    doc = json.loads((ROOT / "examples/Colab.ipynb").read_text(encoding="utf-8"))
    cells = {c["id"]: "".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"}
    for name, body in cells.items():
        compile(body, name, "exec")

    def download(url, **kwargs):
        archive = io.BytesIO()
        with ZipFile(archive, "w") as out:
            for module in ("mlcodec_versions.py", "mlcodec_sparse.py", "mlcodec_packing.py"):
                out.write(ROOT / module, f"mlcodec-{Path(url).stem}/{module}")
        archive.seek(0)
        return archive

    original_run = subprocess.run
    def local_python_only(command, **kwargs):
        assert command[:2] == [sys.executable, "-c"]
        return original_run(command, **kwargs)

    ns = {}
    exec(cells["mlcv-01"], ns)
    ns["run_real"] = False
    monkeypatch.setattr(ns["tempfile"], "tempdir", str(tmp_path))
    monkeypatch.setattr(urllib.request, "urlopen", download)
    monkeypatch.setattr(subprocess, "run", local_python_only)
    previous = os.environ.get("PYTHONPATH")
    exec(cells["mlcv-03"], ns)
    assert os.environ.get("PYTHONPATH") == previous
    assert ns["python"] == sys.executable
    ns["run"](ns["python"], "-c",
              "import sys, mlcodec_versions as m; assert m.__file__ == sys.argv[1]",
              ns["package"] / "mlcodec_versions.py")
    with pytest.raises(RuntimeError, match="original failure"):
        ns["run"](ns["python"], "-c", "raise ValueError('original failure')")
