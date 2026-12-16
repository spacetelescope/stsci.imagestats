#!/usr/bin/env python
import sys
import sysconfig

import numpy
from setuptools import Extension, find_namespace_packages, setup

BEFORE_PYTHON_315 = sys.version_info < (3, 15, 0, "final", 0)
WITH_LIMITED_API = sys.version_info >= (3, 11, 0, "final", 0) and not (
    BEFORE_PYTHON_315 and bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
)

# Setup C module include directories
include_dirs = [numpy.get_include()]
define_macros = []
if WITH_LIMITED_API:
    define_macros.append(
        (
            "Py_LIMITED_API",
            0x030B0000  # PY_VERSION_HEX for 3.11
            if BEFORE_PYTHON_315
            else 0x030F0000,  # PY_VERSION_HEX for 3.15
        )
    )

# Handle MSVC `wcsset` redefinition
if sys.platform == "win32":
    define_macros += [("_CRT_SECURE_NO_WARNING", None), ("__STDC__", 1)]

cflags = sysconfig.get_config_var("CFLAGS")
if cflags:
    extra_compile_args = cflags.split()
    extra_compile_args += ["-Wall", "-Wextra"]
    extra_compile_args += ["-DNDEBUG", "-O2"]
else:
    extra_compile_args = None

SETUPTOOLS_OPTIONS = {}
if WITH_LIMITED_API:
    SETUPTOOLS_OPTIONS["bdist_wheel"] = {
        "py_limited_api": "cp311" if BEFORE_PYTHON_315 else "cp315"
    }

setup(
    packages=find_namespace_packages(where=".", include=["stsci", "stsci.imagestats"]),
    # importing these extension modules is tested in `.github/workflows/build.yml`;
    # when adding new modules here, make sure to add them to the `test_command` entry there
    ext_modules=[
        Extension(
            "stsci.imagestats.buildHistogram",
            ["src/buildHistogram.c"],
            include_dirs=include_dirs,
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
            py_limited_api=WITH_LIMITED_API,
        ),
        Extension(
            "stsci.imagestats.computeMean",
            ["src/computeMean.c"],
            include_dirs=include_dirs,
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
            py_limited_api=WITH_LIMITED_API,
        ),
    ],
    options=SETUPTOOLS_OPTIONS,
)
