"""Compatibility import for the organized calibration package."""
from importlib import import_module as _import_module
from sys import modules as _modules

_modules[__name__] = _import_module("ingot.calibration.minimal_setup.ore_prorata")
