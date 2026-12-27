"""Shared error types used across source adapters and numerical modules."""


class UnsupportedInputError(ValueError):
    """A request uses an input feature outside the implemented contract."""


class UnsupportedScenarioRuleError(UnsupportedInputError):
    """The selected scenario rule has no valuation owner; abort before publication."""


class UnsupportedCcsPaymentControlError(UnsupportedInputError):
    """A CCS request selected an unapplied payment control; abort before publication."""


class MarketSelectionError(ValueError):
    """A selected ORE market role is ambiguous or lacks a declared object."""


class UnsupportedAnalyticsError(ValueError):
    """A native request selects an analytic outside the implemented scope."""
