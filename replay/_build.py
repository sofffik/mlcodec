"""PEP 517 hooks for building Replay from shared sources without editing the checkout.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from setuptools import build_meta


@contextmanager
def _sources():
    here = Path(__file__).resolve().parent
    if (here / "mlcodec_replay").is_dir():  # The sdist already contains everything.
        yield
        return

    root = here.parent
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory)
        for guide in here.glob("*.md"):
            shutil.copyfile(guide, stage / guide.name)
        for name in ("pyproject.toml", "_build.py", "MANIFEST.in", "policy_cpu.json", "Replay_Local.ipynb"):
            shutil.copyfile(here / name, stage / name)
        for name in ("setup.py", "build_lib.py", "LICENSE.md", "COMMERCIAL.md", "AUTHORS"):
            shutil.copyfile(root / name, stage / name)
        (stage / "src_c").mkdir()
        for name in ("fdl4.c", "fdl4_tpl.h", "replay.c"):
            shutil.copyfile(root / "src_c" / name, stage / "src_c" / name)
        package = stage / "mlcodec_replay"
        package.mkdir()
        for source in (root / "mlcodec" / "replay").glob("*.py"):
            if source.name != "_backend.py":
                shutil.copyfile(source, package / source.name)
        shutil.copyfile(root / "mlcodec" / "_tensor.py", package / "_backend.py")

        cwd = Path.cwd()
        os.chdir(stage)
        try:
            yield
        finally:
            os.chdir(cwd)


def build_sdist(sdist_directory, config_settings=None):
    target = os.path.abspath(sdist_directory)
    with _sources():
        return build_meta.build_sdist(target, config_settings)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    target = os.path.abspath(metadata_directory)
    with _sources():
        return build_meta.prepare_metadata_for_build_wheel(target, config_settings)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    target = os.path.abspath(wheel_directory)
    metadata = os.path.abspath(metadata_directory) if metadata_directory is not None else None
    with _sources():
        return build_meta.build_wheel(target, config_settings, metadata)
