"""Shared error types used across source adapters and numerical modules."""


class UnsupportedInputError(ValueError):
    """A request uses an input feature outside the implemented contract."""


class MarketSelectionError(ValueError):
    """A selected ORE market role is ambiguous or lacks a declared object."""


class UnsupportedAnalyticsError(ValueError):
    """A native request selects an analytic outside the implemented scope."""
