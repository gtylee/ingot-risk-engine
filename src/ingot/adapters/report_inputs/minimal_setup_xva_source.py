"""Source-bound XVA post-processing for ORE Examples/MinimalSetup.

The public entrypoint accepts only INGOT's typed MinimalSetup path-run result.
It derives the EUR once-deflated cube from those path marks and numeraires,
then samples credit and discount factors from the independently source-built
PythonORE market closure. It implements only the original inactive-CSA,
zero-MPOR case. The original XML requests 1,000 paths; the retained native
rawcube has 50 future paths and remains a diagnostic reference only.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta
import calendar
import csv
from hashlib import sha256
from io import StringIO
import math
from typing import TYPE_CHECKING
import numpy as np
import QuantLib as ql
from ingot.exposure.kernels import (CreditInputs, DeflatedExposureProfiles,
                                    DiscountedMarkCube, NettingAssignments,
                                    aggregate_exposures,
                                    compute_cva_dva, numeraire_paths_from_date_path)
from ingot.adapters.market_inputs.minimal_setup_credit import MinimalSetupCreditFundingClosure

ORE_MINIMAL_SETUP_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"

PYTHONORE_MINIMAL_SETUP_COMMIT = "e2dff507ce68d30a8f23aa067f4a7112270bf635"

ASOF = date(2016, 2, 5)

TRADE_MATURITY = date(2036, 3, 3)

PYTHONORE_CREDIT_INPUT_SHA256 = (
    ("conventions.xml", "0df963e4eb840944a7a1c4e8a48f11840cf56f52cccf111863cb7fef3c881f62"),
    ("curveconfig.xml", "3570f2ab573292cc58311ba88c9f0c50972c6925614217984ec79fe659a01022"),
    ("market_20160205_flat.txt", "8fcf97652cf938b692a777c05525d8664d46ab6cb1a973ececce4dfd5d66b85a"),
    ("ore.xml", "6c70f82ec28c02051b352f4c63b859e8fa15c4341b41347802f9fae74f4f0f98"),
    ("todaysmarket.xml", "782a7b6a9bc7ee6ef9fe2bdf586a84ba9824f84d54634d379056749e811d44d3"),
)

_PYTHONORE_CREDIT_ROLES = (
    ("credit:BANK", "Default/EUR/BANK_SR_EUR"),
    ("credit:CPTY_A", "Default/EUR/CPTY_A_SR_EUR"),
    ("credit:CPTY_B", "Default/EUR/CPTY_A_SR_EUR"),
    ("funding:BANK_EUR_LEND", "Yield/EUR/EUR1D"),
    ("funding:BANK_EUR_BORROW", "Yield/EUR/EUR1D"),
)

_SOURCE_QUOTES = {
    "CDS/CREDIT_SPREAD/BANK/SR/EUR/1Y": 0.01,
    "RECOVERY_RATE/RATE/BANK/SR/EUR": 0.4,
    "HAZARD_RATE/RATE/CPTY_A/SR/EUR/1Y": 0.01,
    "RECOVERY_RATE/RATE/CPTY_A/SR/EUR": 0.4,
    "ZERO/RATE/EUR/EUR1D/A360/1Y": 0.02,
    "ZERO/RATE/EUR/EUR6M/A360/1Y": 0.021,
}

_BANK_PILLAR = date(2017, 3, 20)

_CPTY_PILLAR = date(2017, 2, 6)

_BANK_HAZARD = 0.01689656957304324

MINIMAL_SETUP_INPUT_SHA256 = (
    ("conventions.xml", "0df963e4eb840944a7a1c4e8a48f11840cf56f52cccf111863cb7fef3c881f62"),
    ("curveconfig.xml", "3570f2ab573292cc58311ba88c9f0c50972c6925614217984ec79fe659a01022"),
    ("fixings_20160205.txt", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("market_20160205_flat.txt", "8fcf97652cf938b692a777c05525d8664d46ab6cb1a973ececce4dfd5d66b85a"),
    ("netting.xml", "d9d417a2fdde485d22c31a255225b885bbc6e20d8a4043c2e623f99f1a761c34"),
    ("ore.xml", "5e40e2e3ba2e130bede875567ca9ad906c61fd7af26d4eed1cf71cb145d8079a"),
    ("portfolio_swap.xml", "2be22ae603855aad976c04e9e45ccee473c7e9a17a78f0c70679f9bf32fe976e"),
    ("pricingengine.xml", "f9b9a6e13cd853c38dc2badf83af764134eee8ed8c791ca4daa3c5e77c5a64ba"),
    ("simulation.xml", "da10df8fa5f86244f66a327039f04db61d67e9bea7a9281869a9e48cff13e03c"),
    ("todaysmarket.xml", "782a7b6a9bc7ee6ef9fe2bdf586a84ba9824f84d54634d379056749e811d44d3"),
)

NETTING_EXPOSURE_COLUMNS = (
    "#NettingSet", "Date", "Time", "EPE", "ENE", "PFE", "ExpectedCollateral",
    "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
)

TRADE_EXPOSURE_COLUMNS = (
    "#TradeId", "Date", "Time", "EPE", "ENE", "AllocatedEPE", "AllocatedENE",
    "PFE", "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
)

XVA_COLUMNS = (
    "#TradeId", "NettingSetId", "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP",
    "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP", "COLVA", "MVA", "OurKVACCR",
    "TheirKVACCR", "OurKVACVA", "TheirKVACVA", "CollateralFloor", "AllocatedCVA",
    "AllocatedDVA", "AllocationMethod", "BaselEPE", "BaselEEPE",
)

@dataclass(frozen=True, slots=True, kw_only=True)
class MinimalSetupSource:
    """Pinned inputs and explicit settings for original MinimalSetup."""

    source_commit: str = ORE_MINIMAL_SETUP_COMMIT
    input_sha256: tuple[tuple[str, str], ...] = MINIMAL_SETUP_INPUT_SHA256
    requested_samples: int = 1000
    trade_id: str = "Swap_20y"
    counterparty: str = "CPTY_A"
    netting_set: str = "CPTY_A"
    cva_enabled: bool = True
    dva_enabled: bool = False
    dva_name: str = "BANK"
    active_csa: bool = False
    mpor_period: str = "0W"
    # MinimalSetup omits this XVA parameter; pinned ORE defaults it to false.
    # The exact raw input hashes above bind this setting for this source only.
    use_double_precision_cubes: bool = False
    base_currency: str
    discount_curve_id: str
    quantile: float = 0.95

    def __post_init__(self) -> None:
        hashes = tuple(sorted(tuple(x) for x in self.input_sha256))
        if (self.source_commit != ORE_MINIMAL_SETUP_COMMIT
                or hashes != MINIMAL_SETUP_INPUT_SHA256
                or self.requested_samples != 1000
                or self.trade_id != "Swap_20y"
                or self.counterparty != "CPTY_A"
                or self.netting_set != "CPTY_A"
                or self.cva_enabled is not True or self.dva_enabled is not False
                or self.dva_name != "BANK" or self.active_csa is not False
                or self.mpor_period != "0W" or self.base_currency != "EUR"
                or self.discount_curve_id != "Yield/EUR/EUR1D"
                or self.quantile != 0.95
                or self.use_double_precision_cubes is not False):
            raise ValueError("only the pinned MinimalSetup inactive-CSA, zero-MPOR request is supported")
        object.__setattr__(self, "input_sha256", hashes)

# Bind the original XML's reporting base and discount selector explicitly;
# the reusable source type has no currency or curve-role fallback.
MINIMAL_SETUP_SOURCE = MinimalSetupSource(
    base_currency="EUR", discount_curve_id="Yield/EUR/EUR1D",
)

def _qldate(day: date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)

def _source_market_digest(market: MinimalSetupCreditFundingClosure,
                          dates: tuple[date, ...]) -> str:
    anchor = _qldate(ASOF)
    samples = tuple((day.isoformat(),
                     float(market.cpty_a.survivalProbability(_qldate(day))).hex(),
                     float(market.bank.survivalProbability(_qldate(day))).hex(),
                     float(market.funding_lend.discount(_qldate(day))).hex(),
                     float(market.cds_discount.discount(_qldate(day))).hex())
                    for day in dates)
    payload = (PYTHONORE_MINIMAL_SETUP_COMMIT, market.asof.isoformat(),
               tuple(sorted(market.source_hashes)), tuple(market.named_roles),
               tuple(sorted(market.quote_values)), market.bank_pillar.isoformat(),
               market.cpty_pillar.isoformat(), float(market.bank_hazard).hex(),
               float(market.cpty_hazard).hex(), samples, anchor.serialNumber())
    return sha256(repr(payload).encode("utf-8")).hexdigest()

def _rebuild_pinned_curve_samples(sample_dates: tuple[date, ...]):
    """Independently rebuild and sample the pinned curves while their as-of is fixed."""
    anchor = _qldate(ASOF)
    target = ql.TARGET()
    spot = target.advance(anchor, 2, ql.Days, ql.Following)
    maturity = target.advance(spot, ql.Period(1, ql.Years), ql.Following)
    accrual = ql.Actual360().yearFraction(anchor, maturity)

    def zero_curve(quote: float) -> ql.YieldTermStructure:
        discount = 1.0 / (1.0 + quote * accrual)
        curve = ql.DiscountCurve((anchor, maturity), (1.0, discount),
                                 ql.Actual360(), target, ql.LogLinear())
        curve.enableExtrapolation()
        return curve

    funding = zero_curve(_SOURCE_QUOTES["ZERO/RATE/EUR/EUR1D/A360/1Y"])
    cds_discount = zero_curve(_SOURCE_QUOTES["ZERO/RATE/EUR/EUR6M/A360/1Y"])
    previous_evaluation_date = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = anchor
        helper = ql.SpreadCdsHelper(
            _SOURCE_QUOTES["CDS/CREDIT_SPREAD/BANK/SR/EUR/1Y"],
            ql.Period(1, ql.Years), 0, ql.WeekendsOnly(), ql.Quarterly,
            ql.ModifiedFollowing, ql.DateGeneration.TwentiethIMM, ql.Actual360(),
            _SOURCE_QUOTES["RECOVERY_RATE/RATE/BANK/SR/EUR"],
            ql.YieldTermStructureHandle(cds_discount), True, True,
            lastPeriodDayCounter=ql.Actual360(True))
        bank = ql.PiecewiseFlatHazardRate(anchor, [helper], ql.Actual365Fixed())
        bank.enableExtrapolation()
        cpty = ql.FlatHazardRate(
            anchor, ql.QuoteHandle(ql.SimpleQuote(
                _SOURCE_QUOTES["HAZARD_RATE/RATE/CPTY_A/SR/EUR/1Y"])), ql.Actual365Fixed())
        cpty.enableExtrapolation()
        bank_hazard = float(bank.hazardRate(_qldate(_BANK_PILLAR)))
        samples = tuple((day,
                         float(bank.survivalProbability(_qldate(day))),
                         float(cpty.survivalProbability(_qldate(day))),
                         float(funding.discount(_qldate(day))),
                         float(cds_discount.discount(_qldate(day))))
                        for day in sample_dates)
    finally:
        ql.Settings.instance().evaluationDate = previous_evaluation_date
    return bank_hazard, samples

def _validate_source_market(market: MinimalSetupCreditFundingClosure,
                            sample_dates: tuple[date, ...] = ()) -> None:
    if not isinstance(market, MinimalSetupCreditFundingClosure):
        raise TypeError("source-built MinimalSetup credit/funding closure required")
    if (market.asof != ASOF
            or dict(market.source_hashes) != dict(PYTHONORE_CREDIT_INPUT_SHA256)
            or tuple(market.named_roles) != _PYTHONORE_CREDIT_ROLES
            or dict(market.quote_values) != _SOURCE_QUOTES
            or market.bank_pillar != _BANK_PILLAR or market.cpty_pillar != _CPTY_PILLAR
            or not math.isclose(market.bank_hazard, _BANK_HAZARD, rel_tol=0.0, abs_tol=1e-14)
            or not math.isclose(market.cpty_hazard, 0.01, rel_tol=0.0, abs_tol=1e-14)
            or market.bank_recovery != 0.4 or market.cpty_recovery != 0.4
            or market.cpty_b is not market.cpty_a
            or market.funding_borrow is not market.funding_lend
            or abs(market.quote_residual) > 1e-10
            or abs(market.instrument_residual) > 1e-10):
        raise ValueError("MinimalSetup credit/funding market is not the pinned PythonORE source closure")

    bank, cpty = market.bank, market.cpty_a
    anchor, bank_pillar, cpty_pillar = map(_qldate, (ASOF, _BANK_PILLAR, _CPTY_PILLAR))
    if (bank.referenceDate() != anchor or cpty.referenceDate() != anchor
            or not math.isclose(bank.hazardRate(bank_pillar), _BANK_HAZARD,
                                rel_tol=0.0, abs_tol=1e-14)
            or not math.isclose(cpty.hazardRate(cpty_pillar), 0.01,
                                rel_tol=0.0, abs_tol=1e-14)
            or not math.isclose(bank.survivalProbability(bank_pillar),
                                0.9812446949543379, rel_tol=0.0, abs_tol=1e-13)):
        raise ValueError("MinimalSetup BANK/CPTY curves differ from the source CDS and hazard construction")

    target = ql.TARGET()
    spot = target.advance(anchor, 2, ql.Days, ql.Following)
    funding_pillar = target.advance(spot, ql.Period(1, ql.Years), ql.Following).to_date()
    check_dates = tuple(dict.fromkeys((ASOF, _BANK_PILLAR, _CPTY_PILLAR,
                                       funding_pillar, *sample_dates)))
    bank_hazard, expected_samples = _rebuild_pinned_curve_samples(check_dates)
    if not math.isclose(bank_hazard, _BANK_HAZARD, rel_tol=0.0, abs_tol=1e-14):
        raise ValueError("independent BANK CDS rebuild differs from the pinned Actual/360(True) quote")
    if any(curve.referenceDate() != anchor or curve.dayCounter().name() != "Actual/360"
           for curve in (market.funding_lend, market.cds_discount)):
        raise ValueError("MinimalSetup source discount curve or Actual/360 convention differs")

    for day, expected_bank_survival, expected_cpty_survival, expected_funding, expected_cds_discount in expected_samples:
        qday = _qldate(day)
        for label, actual, expected in (
                ("BANK survival", market.bank.survivalProbability(qday), expected_bank_survival),
                ("CPTY_A survival", market.cpty_a.survivalProbability(qday), expected_cpty_survival),
                ("EUR1D discount", market.funding_lend.discount(qday), expected_funding),
                ("EUR6M CDS discount", market.cds_discount.discount(qday), expected_cds_discount)):
            if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=2e-13):
                raise ValueError(f"MinimalSetup {label} sample differs from independent source rebuild at {day}")

@dataclass(frozen=True, slots=True)
class MinimalSetupCreditCurves:
    """Survival probabilities sampled from the independently built source curves."""

    market: MinimalSetupCreditFundingClosure
    dates: tuple[date, ...]
    source: MinimalSetupSource = MINIMAL_SETUP_SOURCE

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        if (self.source != MINIMAL_SETUP_SOURCE or not dates or dates[0] != ASOF
                or any(type(day) is not date for day in dates)
                or any(a >= b for a, b in zip(dates, dates[1:]))):
            raise ValueError("MinimalSetup source credit curves require the exact valuation-first date grid")
        _validate_source_market(self.market, dates)
        object.__setattr__(self, "dates", dates)

    @property
    def values(self) -> CreditInputs:
        counterparty = tuple(float(self.market.cpty_a.survivalProbability(_qldate(day)))
                             for day in self.dates)
        own = tuple(float(self.market.bank.survivalProbability(_qldate(day)))
                    for day in self.dates)
        digest = _source_market_digest(self.market, self.dates)
        return CreditInputs(self.dates, counterparty, own, self.market.cpty_recovery,
                            self.market.bank_recovery, "ACT/365F",
                            f"source-MinimalSetup-PythonORE:{digest}")

    @property
    def market_sha256(self) -> str:
        return _source_market_digest(self.market, self.dates)

@dataclass(frozen=True, slots=True)
class MinimalSetupDiscountFactors:
    """EUR1D Basel discount factors sampled from the same source market closure."""

    market: MinimalSetupCreditFundingClosure
    dates: tuple[date, ...]
    source: MinimalSetupSource = MINIMAL_SETUP_SOURCE

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        if (self.source != MINIMAL_SETUP_SOURCE or not dates or dates[0] != ASOF
                or any(type(day) is not date for day in dates)
                or any(a >= b for a, b in zip(dates, dates[1:]))):
            raise ValueError("MinimalSetup EUR1D factors require the exact valuation-first date grid")
        _validate_source_market(self.market, dates)
        object.__setattr__(self, "dates", dates)

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(float(self.market.funding_lend.discount(_qldate(day)))
                     for day in self.dates)

    @property
    def market_sha256(self) -> str:
        return _source_market_digest(self.market, self.dates)
