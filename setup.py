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
        # The package-data globs were expanded in finalize_options(), BEFORE build_lib.py existed to fill
        # mlcodec/_lib, so that list holds no libraries and the wheel would ship without them. Expand them
        # again now that the libraries are on disk. A tree that happened to hold a previous build hid this.
        self.data_files = self.get_data_files()
        super().run()


class BinaryDistribution(Distribution):
    def has_ext_modules(self):            # native library inside: platform-specific, installed to platlib
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        _python, _abi, plat = super().get_tag()
        return 'py3', 'none', plat


setup(distclass=BinaryDistribution, cmdclass={'build_py': BuildPyWithLib, 'bdist_wheel': PlatformWheel})
