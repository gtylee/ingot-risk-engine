"""Errors shared by collateral request parsing and source evidence checks."""


class UnsupportedOreCollateralRequest(ValueError):
    """An ORE collateral request outside the explicitly parsed profile."""
