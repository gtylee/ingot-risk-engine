"""Shared contracts for the source-bound CCS calibration market adapters."""


class ExposureCcsMarketError(ValueError):
    """A selected CCS market object cannot be resolved from its raw sources."""


class ExposureCcsQuoteValueError(ExposureCcsMarketError):
    """A parsed selected quote has an invalid economic value."""


__all__ = ["ExposureCcsMarketError", "ExposureCcsQuoteValueError"]
