"""Standalone, synthetic funding adjustment kernel."""

from .kernel import FundingCurveRole, FundingResult, calculate_funding

__all__ = ["FundingCurveRole", "FundingResult", "calculate_funding"]
