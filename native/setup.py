"""Independent wheel. The parent distribution never invokes this build."""
import os
import platform
import sys
import sysconfig

from setuptools import Extension, setup

flags = ["/std:c++17", "/fp:strict"] if sys.platform == "win32" else [
    "-std=c++17", "-fno-fast-math", "-ffp-contract=off",
]
target = []
if sys.platform == "darwin":
    # libc++ floating-point to_chars first shipped in macOS 13.3.
    minimum = os.environ.setdefault("MACOSX_DEPLOYMENT_TARGET", "14.0")
    target.append("-mmacosx-version-min=" + minimum)
    # A compiler on PATH can default to the other architecture on Apple silicon.
    # Preserve explicit cibuildwheel targets and universal Python's own flags.
    if not os.environ.get("ARCHFLAGS") and "-arch" not in sysconfig.get_config_var("CFLAGS").split():
        target.extend(["-arch", platform.machine()])

setup(py_modules=[], packages=[], ext_modules=[Extension("ingot_report_native", ["format.cpp"],
                             extra_compile_args=flags + target, extra_link_args=target)])
