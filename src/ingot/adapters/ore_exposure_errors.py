"""Errors shared by raw Exposure market assembly adapters."""


class ExposureMarketAssemblyError(ValueError):
    """A raw entrypoint cannot be represented by the selected Exposure market stage."""
