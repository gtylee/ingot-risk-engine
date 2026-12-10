"""Shared typed outputs from source-selected CCS yield curve recipes."""
from __future__ import annotations

from dataclasses import dataclass

import QuantLib as ql

from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup


@dataclass(frozen=True, slots=True)
class CcsYieldRecipe:
    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar, ...]
    cashflows: tuple[RateHelperCashflowGroup, ...] = ()
