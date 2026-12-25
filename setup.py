"""Builds the compiled Z80 core; the rest of the metadata is in pyproject.toml.

The extension is optional: without a C compiler the install still succeeds and
the pure-Python core is used.
"""
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except OSError as exc:  # compiler not found; `optional` misses this case
            self.warn(f"compiled Z80 core not built: {exc}")


extensions = cythonize([Extension("pygear.cpu.z80_cy", ["pygear/cpu/z80_cy.pyx"])])
for ext in extensions:
    ext.optional = True  # cythonize() drops this if set on the input

setup(cmdclass={"build_ext": OptionalBuildExt}, ext_modules=extensions)
