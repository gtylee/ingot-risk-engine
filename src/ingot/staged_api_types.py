"""Immutable contracts for the staged native product workflow."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping, TYPE_CHECKING

import numpy as np

from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.cashflows import CashflowSpec
from ingot.cashflows.native_path_book import OvernightPathCoupon
from ingot.domain.equity_option import EquityOptionContract
from ingot.exposure.kernels import NettingAssignments, TradeMarkCube
from ingot.market.equity_option import EquityOptionMarket
from ingot.native_lgm_generation import PreparedNativeLgmMarket
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket

if TYPE_CHECKING:
    from ingot.collateral.types import (
        CsaTerms, MarginEventSchedule, CloseoutSchedule, GapCashflowPaths,
        CollateralStatePaths, CollateralizedCloseoutPaths,
    )
    from ingot.exposure.sampling_results import ExposureMeasureResult


@dataclass(frozen=True, slots=True)
class PreparedPlan:
    """Immutable resolved swap terms and model/curve inputs, with no path draw."""

    request: AnalyticsRequest
    cashflows: tuple[CashflowSpec, ...]
    overnight_coupons: tuple[OvernightPathCoupon, ...]
    market_plan: PreparedNativeLgmMarket
    assignments: NettingAssignments


@dataclass(frozen=True, slots=True)
class EquityOptionPlan:
    """Prepared European equity option with explicitly resolved market roles."""

    request: AnalyticsRequest
    contract: EquityOptionContract
    market: EquityOptionMarket


@dataclass(frozen=True, slots=True)
class StagedScenarios:
    """A generated LGM market and its retained path identity."""

    market: LgmScenarioMarket
    observations: tuple[date, ...]
    plan: PreparedPlan

    def __post_init__(self):
        if not isinstance(self.market, LgmScenarioMarket):
            raise TypeError("StagedScenarios requires a typed LgmScenarioMarket")
        observations = tuple(self.observations)
        if (not observations or observations[0] != self.market.paths.grid.calendar_dates[0]
                or any(a >= b for a, b in zip(observations, observations[1:]))
                or not set(observations) <= set(self.market.paths.grid.calendar_dates)):
            raise ValueError("scenario observations must be dated rows on the scenario grid")
        object.__setattr__(self, "observations", observations)


@dataclass(frozen=True, slots=True)
class SwapValuations:
    """Signed raw marks and paid flows from one market and path identity."""

    dates: tuple[date, ...]
    identity: ScenarioIdentity
    trade_ids: tuple[str, ...]
    marks: Mapping[str, np.ndarray]
    paid_flows: Mapping[str, np.ndarray]
    raw_cube: TradeMarkCube
    assignments: NettingAssignments

    def __post_init__(self):
        dates, ids = tuple(self.dates), tuple(self.trade_ids)
        if (not isinstance(self.identity, ScenarioIdentity) or not dates
                or dates[0] != self.identity.clock_reference_date
                or self.raw_cube.identity != self.identity or self.raw_cube.dates != dates
                or self.raw_cube.trade_ids != ids or self.assignments.trade_ids != ids):
            raise ValueError("valuation dates, trades and scenario identity must match")
        marks, paid = {}, {}
        expected = (len(dates), len(self.identity.path_ids))
        if set(self.marks) != set(ids) or set(self.paid_flows) != set(ids):
            raise ValueError("each swap must have both mark and paid-flow paths")
        for target, source in ((marks, self.marks), (paid, self.paid_flows)):
            for key in ids:
                value = np.asarray(source[key], dtype=float).copy()
                if value.shape != expected or not np.isfinite(value).all():
                    raise ValueError("swap path arrays must be finite [date,path] matrices")
                value.setflags(write=False)
                target[key] = value
        for index, key in enumerate(ids):
            if not np.array_equal(marks[key], np.asarray(self.raw_cube.marks.row(index)).T):
                raise ValueError("raw cube marks must equal the signed valuation mark arrays")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "marks", MappingProxyType(marks))
        object.__setattr__(self, "paid_flows", MappingProxyType(paid))


@dataclass(frozen=True, slots=True)
class EquityLogSpotStates:
    """Caller supplied log-spot vector with dated, ordered scenario identity."""

    date: date
    log_spots: np.ndarray
    identity: ScenarioIdentity

    def __post_init__(self):
        values = np.asarray(self.log_spots, dtype=np.float64).copy()
        if (not isinstance(self.identity, ScenarioIdentity) or self.date != self.identity.clock_reference_date
                or self.identity.measure != "EQUITY_LOG_SPOT"
                or self.identity.base_currency != self.identity.measure_currency
                or values.shape != (len(self.identity.path_ids),) or not np.isfinite(values).all()):
            raise ValueError("equity log-spot states require a finite path vector and explicit scenario identity")
        values.setflags(write=False)
        object.__setattr__(self, "log_spots", values)


@dataclass(frozen=True, slots=True)
class EquityOptionValuations:
    """Scenario conditional Black values and their supplied log-spot states."""

    trade_id: str
    netting_set: str
    currency: str
    date: date
    identity: ScenarioIdentity
    log_spots: np.ndarray
    marks: np.ndarray
    base_npv: float

    def __post_init__(self):
        logs = np.asarray(self.log_spots, dtype=np.float64).copy()
        marks = np.asarray(self.marks, dtype=np.float64).copy()
        if (not self.trade_id or not self.netting_set or not isinstance(self.identity, ScenarioIdentity)
                or self.date != self.identity.clock_reference_date
                or self.currency.upper() != self.identity.base_currency
                or self.currency.upper() != self.identity.measure_currency
                or logs.shape != (len(self.identity.path_ids),) or marks.shape != logs.shape
                or not np.isfinite(logs).all() or not np.isfinite(marks).all()
                or not np.isfinite(self.base_npv)):
            raise ValueError("equity option value axes and identity must match")
        logs.setflags(write=False)
        marks.setflags(write=False)
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "log_spots", logs)
        object.__setattr__(self, "marks", marks)


@dataclass(frozen=True, slots=True)
class PairedCollateralRequest:
    """Same-cube cash VM and frozen-VM closeout inputs for one netting set."""

    netting_set: str
    terms: CsaTerms
    margin_schedule: MarginEventSchedule
    closeout_schedule: CloseoutSchedule
    gap_cashflows: GapCashflowPaths
    initial_vm: float = 0.0

    def __post_init__(self):
        from ingot.collateral.types import (
            CsaTerms, MarginEventSchedule, CloseoutSchedule, GapCashflowPaths,
        )
        if (not isinstance(self.netting_set, str) or not self.netting_set.strip()
                or not isinstance(self.terms, CsaTerms)
                or not isinstance(self.margin_schedule, MarginEventSchedule)
                or not isinstance(self.closeout_schedule, CloseoutSchedule)
                or not isinstance(self.gap_cashflows, GapCashflowPaths)
                or isinstance(self.initial_vm, bool) or not np.isfinite(self.initial_vm)):
            raise ValueError("paired collateral requires typed same-currency VM and closeout inputs")


@dataclass(frozen=True, slots=True)
class StagedExposureResult:
    """Unsecured profiles and explicitly collateralized closeout outputs."""

    by_netting_set: Mapping[str, ExposureMeasureResult]
    collateral: CollateralStatePaths | None = None
    closeout: CollateralizedCloseoutPaths | None = None
    collateralized_by_netting_set: Mapping[str, ExposureMeasureResult] | None = None

    def __post_init__(self):
        if (self.collateral is None) != (self.closeout is None):
            raise ValueError("staged collateral state and frozen-VM closeout are a paired result")
        collateralized = dict(self.collateralized_by_netting_set or {})
        if self.closeout is None and collateralized:
            raise ValueError("collateralized exposure measures require a paired closeout result")
        if self.closeout is not None and tuple(collateralized) != (self.closeout.netting_set,):
            raise ValueError("collateralized measures must identify the exact closeout netting set")
        object.__setattr__(self, "by_netting_set", MappingProxyType(dict(self.by_netting_set)))
        object.__setattr__(self, "collateralized_by_netting_set", MappingProxyType(collateralized))

    @property
    def unsecured_by_netting_set(self):
        """Uncollateralized exposure measures; ``by_netting_set`` remains the facade alias."""
        return self.by_netting_set

    @property
    def collateralized_closeout(self):
        """Raw collateralized closeout exposure, indexed by default event and path."""
        return self.closeout


__all__ = ["PreparedPlan", "EquityOptionPlan", "StagedScenarios", "SwapValuations",
           "EquityLogSpotStates", "EquityOptionValuations", "PairedCollateralRequest",
           "StagedExposureResult"]
