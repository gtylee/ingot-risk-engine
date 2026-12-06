"""Bounded source-backed additional results for the Exposure EUR/USD portfolio."""
from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from math import isclose, isfinite, sqrt
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.domain import EvaluatedFXForward, FXForward, PricingResult, RunRequest
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurClosure,
    ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)
from ingot.market_types import BuiltMarket
from ingot.market.fx import fx_spot_conversion_factor
from ingot.pricing import price
from ingot.adapters.report_inputs.fx_forward_additional_results import (populate_fx_forward_additional_results)
from ingot.reports.additional_result_events import (AdditionalResultsEventContext)
from ingot.reports.additional_result_schema import (AdditionalTradeResults)
from ingot.reports.additional_result_values import (AdditionalCashflowResult)

_EXPOSURE_FX_SOURCE_SHA256 = {
    "portfolio": "c0003e6b9d4f4701a0a39a6bd0a6aab30f89b6dddc1059ab55eee0762f9e0660",
    "ore_fx": "762cf6cec5b1f67135c99e606986b8073ad3454ad815d70e6fad094412088cb3",
    "pricingengine": "dc2eb9910b26740009dbf8ff7e04a1b00251a5b26b005f97b2534c267d1e148d",
}

class ExposureFxAdditionalResultsError(ValueError):
    """The raw Exposure FX report request is outside the supported slice."""

@dataclass(frozen=True, slots=True)
class ExposureFxAdditionalResultsPopulation:
    """Source, valuation and report rows produced from one bounded request."""

    source_sha256: tuple[tuple[str, str], ...]
    market: BuiltMarket
    evaluations: tuple[EvaluatedFXForward, ...]
    pricing: PricingResult
    rows: tuple[AdditionalTradeResults, ...]

    def __post_init__(self) -> None:
        source_sha256 = tuple(tuple(item) for item in self.source_sha256)
        evaluations, rows = tuple(self.evaluations), tuple(self.rows)
        if not isinstance(self.market, BuiltMarket) or not isinstance(self.pricing, PricingResult):
            raise ExposureFxAdditionalResultsError("population requires BuiltMarket and PricingResult")
        if self.market.base_currency != self.pricing.context.base_currency:
            raise ExposureFxAdditionalResultsError(
                "FX report population market and pricing result use different base currencies"
            )
        if not source_sha256 or any(len(item) != 2 for item in source_sha256):
            raise ExposureFxAdditionalResultsError("population must retain source SHA-256 provenance")
        if not evaluations or len(evaluations) != len(rows):
            raise ExposureFxAdditionalResultsError("population evaluations and report rows must be nonempty and aligned")
        ids = tuple(item.trade_id for item in evaluations)
        if (len(set(ids)) != len(ids) or tuple(row.trade_id for row in rows) != ids
                or tuple(trade.trade_id for trade in self.pricing.trades) != ids):
            raise ExposureFxAdditionalResultsError("population must preserve one-to-one request trade ordering")
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "evaluations", evaluations)
        object.__setattr__(self, "rows", rows)

@dataclass(frozen=True, slots=True)
class ExposureFxOptionEvaluation:
    """One raw-source FX option NPV in sold and base currencies."""

    trade_id: str
    expiry: date
    strike: float
    npv_currency: str
    npv_local: float
    npv_base: float
    expired: bool

    def __post_init__(self) -> None:
        if (not isinstance(self.trade_id, str) or not self.trade_id.strip()
                or self.npv_currency != "USD" or type(self.expired) is not bool):
            raise ExposureFxAdditionalResultsError("invalid source FX option evaluation identity")
        if (not isinstance(self.expiry, date) or isinstance(self.strike, bool)
                or not isinstance(self.strike, (int, float))
                or not isfinite(self.strike) or self.strike <= 0):
            raise ExposureFxAdditionalResultsError("FX option expiry and strike must be valid")
        if (isinstance(self.npv_local, bool) or isinstance(self.npv_base, bool)
                or not isinstance(self.npv_local, (int, float))
                or not isinstance(self.npv_base, (int, float))
                or not isfinite(self.npv_local) or not isfinite(self.npv_base)):
            raise ExposureFxAdditionalResultsError("FX option NPVs must be finite")

@dataclass(frozen=True, slots=True)
class ExposureFxOptionPopulation:
    """Raw source, QL prices, and native additional-result rows for three options."""

    source_sha256: tuple[tuple[str, str], ...]
    market: BuiltMarket
    evaluations: tuple[ExposureFxOptionEvaluation, ...]
    rows: tuple[AdditionalTradeResults, ...]

    def __post_init__(self) -> None:
        source_sha256 = tuple(tuple(item) for item in self.source_sha256)
        evaluations, rows = tuple(self.evaluations), tuple(self.rows)
        ids = tuple(item.trade_id for item in evaluations)
        if (not isinstance(self.market, BuiltMarket) or self.market.base_currency not in {"EUR", "USD"}
                or not source_sha256 or any(len(item) != 2 for item in source_sha256)
                or not ids or len(ids) != len(set(ids))
                or tuple(row.trade_id for row in rows) != ids
                or any(row.product != "FxOption" for row in rows)):
            raise ExposureFxAdditionalResultsError("FX option population must preserve source ordering and provenance")
        for evaluation in evaluations:
            try:
                factor = fx_spot_conversion_factor(
                    self.market.fx_spots_asof,
                    evaluation.npv_currency,
                    self.market.base_currency,
                )
            except ValueError as exc:
                raise ExposureFxAdditionalResultsError(
                    f"FX option population has no explicit source conversion to base "
                    f"{self.market.base_currency}: {exc}"
                ) from exc
            if not isclose(evaluation.npv_local * factor, evaluation.npv_base,
                           rel_tol=1e-12, abs_tol=1e-10):
                raise ExposureFxAdditionalResultsError(
                    f"FX option {evaluation.trade_id} local/base NPV does not reconcile"
                )
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "evaluations", evaluations)
        object.__setattr__(self, "rows", rows)

@dataclass(frozen=True, slots=True)
class _ExposureFxOptionTerms:
    trade_id: str
    counterparty: str
    netting_set: str
    expiry: date
    call_put: str
    bought_currency: str
    bought_amount: float
    sold_currency: str
    sold_amount: float

    @property
    def strike(self) -> float:
        return self.sold_amount / self.bought_amount
