"""Public INGOT package surface."""
from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

# Load the homonymous subpackage once before resolving root exports. Python
# assigns it to this package's "exposure" attribute on its first import.
# Release that binding so the staged exposure function owns the public name.
if "__all__" not in globals():
    _import_module(".exposure", __name__)
    globals().pop("exposure", None)

if _TYPE_CHECKING:
    from ._public_api import *


def _load_exports():
    if "__all__" in globals():
        return
    public = _import_module("._public_api", __name__)
    globals().update({name: getattr(public, name) for name in public.__all__})
    globals()["__all__"] = public.__all__


def __getattr__(name):
    if not name.startswith("_") or name == "__all__":
        _load_exports()
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    _load_exports()
    return sorted(globals())
