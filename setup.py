"""Build hooks for the mlcodec package: compile the fdl4 library into mlcodec/_lib during the build, and tag the wheel for the
platform (the library is native code, but it does not use the Python C API, so one wheel works for every Python 3).
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import os
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:                       # older setuptools
    from wheel.bdist_wheel import bdist_wheel

HERE = os.path.dirname(os.path.abspath(__file__))


class BuildPyWithLib(build_py):
    def run(self):
        subprocess.check_call([sys.executable, os.path.join(HERE, 'build_lib.py')])
        stale = os.path.join(self.build_lib, 'mlcodec', '_lib')   # files left by an earlier build must not ship
        if os.path.isdir(stale):
            shutil.rmtree(stale)
        # setuptools computes build_py.data_files lazily and caches it, and egg_info reads it BEFORE this
        # method runs, while mlcodec/_lib is still empty on a clean checkout. The cached list then holds no
        # libraries and the wheel ships without them. Drop the cache so the package-data globs are expanded
        # again now that the libraries are on disk. A tree that already held an earlier build hid this.
        self.__dict__.pop('data_files', None)
        super().run()


class BinaryDistribution(Distribution):
    def has_ext_modules(self):            # native library inside: platform-specific, installed to platlib
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        _python, _abi, plat = super().get_tag()
        return 'py3', 'none', plat


setup(distclass=BinaryDistribution, cmdclass={'build_py': BuildPyWithLib, 'bdist_wheel': PlatformWheel})
