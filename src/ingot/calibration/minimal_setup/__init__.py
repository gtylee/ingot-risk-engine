"""MinimalSetup market quotes and source-bound calibration workflows."""
from . import quotes as _quotes

for _name, _value in vars(_quotes).items():
    if not _name.startswith("__"):
        globals()[_name] = _value

__all__ = [name for name in globals() if not name.startswith("_")]
for _value in (MinimalEurQuoteTarget, MinimalEurSurfaceBasket,
               build_minimal_eur_quote_target, build_minimal_eur_surface_basket):
    _value.__module__ = __name__
