"""Shared contracts for the source-bound CCS calibration market adapters."""


class ExposureCcsMarketError(ValueError):
    """A selected CCS market object cannot be resolved from its raw sources."""


__all__ = ["ExposureCcsMarketError"]
