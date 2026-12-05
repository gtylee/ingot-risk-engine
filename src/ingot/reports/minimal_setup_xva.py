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
from ingot.market.minimal_setup_credit import MinimalSetupCreditFundingClosure

if TYPE_CHECKING:
    from ingot.scenario_pricing.minimal_setup_xva import MinimalSetupSwapXvaDiagnostic
    from ingot.scenario_pricing.minimal_setup_joint_xva import MinimalSetupJointXvaRun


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


@dataclass(frozen=True, slots=True)
class MinimalSetupSource:
    """Pinned inputs and the requested original MinimalSetup settings."""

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
    base_currency: str = "EUR"
    discount_curve_id: str = "Yield/EUR/EUR1D"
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
                or self.quantile != 0.95):
            raise ValueError("only the pinned MinimalSetup inactive-CSA, zero-MPOR request is supported")
        object.__setattr__(self, "input_sha256", hashes)


MINIMAL_SETUP_SOURCE = MinimalSetupSource()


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


@dataclass(frozen=True, slots=True)
class OreCsvTable:
    """A fixed-width ORE report table, with the first column marked as its key."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    precision: tuple[int | None, ...]

    def __post_init__(self) -> None:
        columns = tuple(self.columns)
        rows = tuple(tuple(row) for row in self.rows)
        precision = tuple(self.precision)
        if (not columns or not columns[0].startswith("#") or len(precision) != len(columns)
                or not rows or any(len(row) != len(columns) for row in rows)):
            raise ValueError("ORE report rows must match a non-empty keyed column schema")
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "precision", precision)

    def to_csv(self) -> str:
        stream = StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(self.columns)
        for row in self.rows:
            rendered = []
            for value, precision in zip(row, self.precision):
                if value is None:
                    rendered.append("#N/A")
                elif isinstance(value, date):
                    rendered.append(value.isoformat())
                elif isinstance(value, float) and precision is not None:
                    rendered.append(f"{value:.{precision}f}")
                else:
                    rendered.append(str(value))
            writer.writerow(rendered)
        return stream.getvalue()


@dataclass(frozen=True, slots=True)
class MinimalSetupXvaOutput:
    profile: DeflatedExposureProfiles
    netting_exposure_report: OreCsvTable
    trade_exposure_report: OreCsvTable
    xva_report: OreCsvTable
    cva: float
    dva: float
    requested_samples: int
    actual_samples: int
    sample_count_status: str
    source_commit: str
    source_input_sha256: tuple[tuple[str, str], ...]
    path_cube_sha256: str
    credit_market_commit: str
    credit_market_input_sha256: tuple[tuple[str, str], ...]
    credit_market_sha256: str
    run_id: str
    ordinary_t0_npv: float
    simulation_t0_npv: float
    historical_reference_samples: int = 50
    historical_reference_status: str = "DIAGNOSTIC_ONLY"
    csa_active: bool = False
    mpor_period: str = "0W"
    counterparty_curve_id: str = "CPTY_A_SR_EUR"
    own_curve_id: str = "BANK_SR_EUR"
    deflation_count: int = 1


def _actual_actual_isda(start: date, end: date) -> float:
    if end < start:
        raise ValueError("date grid cannot precede the valuation date")
    result = 0.0
    cursor = start
    while cursor < end:
        boundary = date(cursor.year + 1, 1, 1)
        stop = min(boundary, end)
        result += (stop - cursor).days / (366.0 if calendar.isleap(cursor.year) else 365.0)
        cursor = stop
    return result


def _path_cube_sha256(cube: DiscountedMarkCube) -> str:
    digest = sha256()
    for value in (cube.identity.run_id, cube.currency, cube.clock_id,
                  cube.identity.base_currency, cube.identity.measure_currency,
                  cube.identity.measure, cube.identity.clock_reference_date.isoformat(),
                  cube.identity.day_counter, *cube.trade_ids,
                  *(d.isoformat() for d in cube.dates)):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    for path_id in cube.path_ids:
        digest.update(type(path_id).__name__.encode("ascii"))
        digest.update(b":")
        digest.update(repr(path_id).encode("utf-8"))
        digest.update(b"\0")
    for trade in cube.values:
        for path in trade:
            for value in path:
                digest.update(float(value).hex().encode("ascii"))
                digest.update(b"\0")
    return digest.hexdigest()


def _exposure_rows(profile: DeflatedExposureProfiles, discount_values: tuple[float, ...],
                   initial_npv: float) -> tuple[tuple[object, ...], ...]:
    dates = profile.dates
    times = tuple(_actual_actual_isda(ASOF, day) for day in dates)
    basel_ee = tuple(profile.epe[i] / discount_values[i] for i in range(len(dates)))
    basel_eee = []
    running_max = 0.0
    for value in basel_ee:
        running_max = max(running_max, value)
        basel_eee.append(running_max)

    time_weighted_epe = [profile.epe[0]]
    time_weighted_eepe = [profile.epe[0]]
    weighted_epe = weighted_eepe = 0.0
    for i in range(1, len(dates)):
        if dates[i] <= TRADE_MATURITY:
            dt = times[i] - times[i - 1]
            weighted_epe += basel_ee[i] * dt
            weighted_eepe += basel_eee[i] * dt
            time_weighted_epe.append(weighted_epe / times[i])
            time_weighted_eepe.append(weighted_eepe / times[i])
        else:
            # ORE's time-weighted Basel vectors are zero after netting-set maturity.
            time_weighted_epe.append(0.0)
            time_weighted_eepe.append(0.0)

    rows = []
    for i, day in enumerate(dates):
        rows.append((
            "CPTY_A", day, times[i], profile.epe[i], profile.ene[i], profile.pfe[i],
            initial_npv if i == 0 else 0.0, basel_ee[i], basel_eee[i],
            time_weighted_epe[i], time_weighted_eepe[i],
        ))
    return tuple(rows)


def _postprocess_components(
    cube: DiscountedMarkCube,
    credit: CreditInputs,
    discount_dates: tuple[date, ...],
    discount_values: tuple[float, ...],
    *,
    source: MinimalSetupSource,
    path_cube_sha256: str,
    credit_market_sha256: str,
    run_id: str,
    simulation_t0_npv: float | None = None,
) -> MinimalSetupXvaOutput:
    """Pure report calculation, kept private behind the source-run entrypoint."""
    if (cube.trade_ids != (source.trade_id,) or cube.currency != "EUR"
            or cube.identity.base_currency != "EUR" or cube.identity.measure_currency != "EUR"
            or cube.identity.clock_reference_date != ASOF or cube.dates[0] != ASOF):
        raise ValueError("path cube must be the source Swap_20y EUR run on the pinned as-of date")
    if credit.dates != cube.dates or credit.clock_id != cube.identity.day_counter:
        raise ValueError("source credit survival profiles must match the path dates and clock")
    if discount_dates != cube.dates or len(discount_values) != len(cube.dates):
        raise ValueError("EUR1D discount factors must match the path date grid")
    if any(not math.isclose(x, cube.values[0][0][0], rel_tol=0.0, abs_tol=1e-12)
           for x in (path[0] for path in cube.values[0])):
        raise ValueError("the MinimalSetup time-zero NPV must be identical across scenario paths")

    assignments = NettingAssignments((source.trade_id,), (source.netting_set,))
    profile = aggregate_exposures(cube, assignments, quantile=source.quantile)[source.netting_set]
    xva = compute_cva_dva(profile, credit)
    initial_npv = cube.values[0][0][0]
    exposure_rows = _exposure_rows(profile, discount_values, initial_npv)
    basel_cutoff = date(ASOF.year + 1, ASOF.month, ASOF.day) + timedelta(days=4)
    while basel_cutoff.weekday() >= 5:
        basel_cutoff += timedelta(days=1)
    eligible = [i for i, day in enumerate(profile.dates) if day <= basel_cutoff]
    if not eligible:
        raise ValueError("MinimalSetup path grid has no Basel exposure observation")
    xva_basel_epe = float(exposure_rows[eligible[-1]][9])
    xva_basel_eepe = float(exposure_rows[eligible[-1]][10])

    netting_table = OreCsvTable(
        NETTING_EXPOSURE_COLUMNS, exposure_rows,
        (None, None, 6, 2, 2, 2, 2, 2, 2, 2, 2),
    )
    trade_rows = tuple(
        (source.trade_id, row[1], row[2], row[3], row[4], 0.0, 0.0,
         row[5], row[7], row[8], row[9], row[10])
        for row in exposure_rows
    )
    trade_table = OreCsvTable(
        TRADE_EXPOSURE_COLUMNS, trade_rows,
        (None, None, 6, 0, 0, 0, 0, 0, 0, 0, 2, 2),
    )

    aggregate_row = (
        "", source.netting_set, xva.cva, xva.dva,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, xva.cva, xva.dva, "None", xva_basel_epe, xva_basel_eepe,
    )
    trade_xva_row = (
        source.trade_id, source.netting_set, xva.cva, xva.dva,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None, None, None, None, None, None,
        0.0, 0.0, "None", xva_basel_epe, xva_basel_eepe,
    )
    xva_table = OreCsvTable(XVA_COLUMNS, (aggregate_row, trade_xva_row),
                            (None, None, *(2 for _ in range(17)), None, 2, 2))
    actual_samples = len(cube.path_ids)
    return MinimalSetupXvaOutput(
        profile, netting_table, trade_table, xva_table, xva.cva, xva.dva,
        source.requested_samples, actual_samples,
        "SAMPLE_COUNT_MATCH" if actual_samples == source.requested_samples
        else "DIAGNOSTIC_ONLY_SAMPLE_COUNT_MISMATCH",
        source.source_commit, source.input_sha256, path_cube_sha256,
        PYTHONORE_MINIMAL_SETUP_COMMIT, PYTHONORE_CREDIT_INPUT_SHA256,
        credit_market_sha256, run_id, initial_npv,
        initial_npv if simulation_t0_npv is None else simulation_t0_npv,
    )


def _source_discounted_cube(run: "MinimalSetupSwapXvaDiagnostic",
                            source: MinimalSetupSource) -> DiscountedMarkCube:
    """Select the exact source runner's marks and deflate once with its numeraires."""
    paths, values, portfolio = run.paths, run.values, run.cube
    grid_dates = tuple(paths.grid.calendar_dates)
    if (run.contract.trade_id != source.trade_id or run.contract.asof != ASOF
            or run.contract.currency != "EUR" or values.identity != paths.identity
            or values.dates != grid_dates or values.trade_id != source.trade_id
            or portfolio.marks.identity != paths.identity
            or portfolio.marks.dates != grid_dates
            or portfolio.marks.trade_ids != (source.trade_id,)
            or portfolio.marks.path_ids != paths.identity.path_ids
            or portfolio.marks.currency != "EUR"
            or portfolio.assignments != NettingAssignments((source.trade_id,),
                                                           (source.netting_set,))
            or portfolio.ordinary_t0 != (run.contract.npv,)
            or not values.source_digest or not values.model_spec_fingerprint):
        raise ValueError("MinimalSetup XVA requires the exact source-bound swap path result")
    native_market = dict(run.actual.closure.source_hashes)
    credit_market = dict(run.credit_market.source_hashes)
    run_sources = dict(run.source_hashes)
    shared_market_files = ("curveconfig.xml", "conventions.xml",
                           "todaysmarket.xml", "market_20160205_flat.txt")
    if (not native_market or any(native_market.get(name) != credit_market.get(name)
                                 for name in shared_market_files)
            or any(run_sources.get("pythonore-" + name) != digest
                   for name, digest in credit_market.items())):
        raise ValueError("MinimalSetup paths and credit curves do not share their source market")
    _validate_source_market(run.credit_market)
    # Re-enter the path-result's own binding check. The saved cube and values
    # must also agree byte-for-byte with the source pricing result.
    values.deflated_gain(paths)
    for path_index, path in enumerate(portfolio.marks.marks[0]):
        for date_index, mark in enumerate(path):
            if mark != float(values.marks_eur[date_index, path_index]):
                raise ValueError("MinimalSetup path marks were altered after source pricing")
    if (not math.isclose(values.ordinary_t0, portfolio.ordinary_t0[0],
                         rel_tol=0.0, abs_tol=1e-10)
            or any(path[0] != portfolio.marks.marks[0][0][0]
                   for path in portfolio.marks.marks[0])):
        raise ValueError("MinimalSetup ordinary t0 or path t0 is inconsistent with the source result")

    grid = tuple((day - ASOF).days / 365.0 for day in grid_dates)
    if (tuple(paths.grid.model_times) != grid or paths.grid.model_clock != "ACT/365F"
            or paths.identity.measure != "DOMESTIC_BANK_ACCOUNT"
            or paths.identity.base_currency != "EUR"
            or paths.identity.measure_currency != "EUR"):
        raise ValueError("MinimalSetup path clock or EUR measure differs from its source run")

    full_numeraire_date_path = tuple(
        tuple(math.exp(float(paths.log_domestic_account[di, pi]))
              for pi in range(len(paths.identity.path_ids)))
        for di in range(len(grid_dates)))
    full_numeraires = numeraire_paths_from_date_path(
        grid_dates, full_numeraire_date_path, clock_id=paths.grid.model_clock,
        identity=paths.identity)
    simulation_view = portfolio.deflated(full_numeraires, view="simulation")
    simulation_profile = aggregate_exposures(
        simulation_view, portfolio.assignments, quantile=source.quantile)[source.netting_set]
    if run.exposures.dates != simulation_profile.dates or any(
            abs(getattr(run.exposures, field)[i] - getattr(simulation_profile, field)[i]) > 1e-10
            for field in ("epe", "ene", "pfe") for i in range(len(simulation_profile.dates))):
        raise ValueError("MinimalSetup path arrays were altered after exposure aggregation")

    # Match the source report's ordinary t0 while preserving the simulated
    # marks as a distinct view. The cube overlay applies the ordinary/simulation
    # NPV correction once in numeraire-deflated units.
    all_dates_discounted = portfolio.deflated(full_numeraires, view="ordinary_overlay")

    report_dates = (ASOF, *run.observation_dates)
    positions = tuple(grid_dates.index(day) for day in report_dates)
    selected_values = (tuple(
        tuple(tuple(all_dates_discounted.values[0][path_index][index]
                    for index in positions)
              for path_index in range(len(paths.identity.path_ids)))
    ),)
    return DiscountedMarkCube((source.trade_id,), report_dates, selected_values,
                              "EUR", paths.grid.model_clock, paths.identity.path_ids,
                              paths.identity)


def postprocess_minimal_setup(run: "MinimalSetupSwapXvaDiagnostic") -> MinimalSetupXvaOutput:
    """Emit MinimalSetup reports from the exact source-bound INGOT path run.

    The run result is the only public input. Credit and discount arrays are
    sampled from its independently source-built PythonORE closure, and the
    path cube is derived from its source pricing marks and matching numeraires.
    The source has inactive CSA and zero MPOR, so closeout uses same-date marks.
    Although ``dva=N``, source ORE emits DVA when ``dvaName=BANK`` is selected.
    """
    from ingot.scenario_pricing.minimal_setup_xva import MinimalSetupSwapXvaDiagnostic

    if not isinstance(run, MinimalSetupSwapXvaDiagnostic):
        raise TypeError("MinimalSetup post-processing requires MinimalSetupSwapXvaDiagnostic")
    source = MINIMAL_SETUP_SOURCE
    dates = (ASOF, *run.observation_dates)
    if dates[-1] != max(dates) or any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError("MinimalSetup observation dates must be strictly increasing")
    credit = MinimalSetupCreditCurves(run.credit_market, dates, source)
    discount = MinimalSetupDiscountFactors(run.credit_market, dates, source)
    cube = _source_discounted_cube(run, source)
    return _postprocess_components(
        cube, credit.values, discount.dates, discount.values, source=source,
        path_cube_sha256=_path_cube_sha256(cube),
        credit_market_sha256=credit.market_sha256,
        run_id=run.paths.identity.run_id,
        simulation_t0_npv=float(run.values.marks_eur[0, 0]),
    )


def postprocess_minimal_setup_joint(
    run: "MinimalSetupJointXvaRun",
) -> MinimalSetupXvaOutput:
    """Emit XVA diagnostics from the source-bound joint EUR/GBP/FX path run.

    The joint path generator uses ORE's Actual/Actual ISDA process clock and
    LGM measure. Source credit curves are sampled by date; their probabilities
    are passed to the endpoint kernel with the same date-clock identity.
    """
    from ingot.scenario_pricing.minimal_setup_joint_xva import MinimalSetupJointXvaRun

    if not isinstance(run, MinimalSetupJointXvaRun):
        raise TypeError("MinimalSetup joint XVA post-processing requires its typed source run")
    source = MINIMAL_SETUP_SOURCE
    if (dict(run.source_input_sha256) != dict(MINIMAL_SETUP_INPUT_SHA256)
            or dict(run.companion_input_sha256).get("ore.xml")
               != dict(PYTHONORE_CREDIT_INPUT_SHA256)["ore.xml"]
            or run.contract.trade_id != source.trade_id
            or run.contract.asof != ASOF or run.contract.currency != "EUR"
            or run.contract.coupon_projection != "at_par"
            or run.paths.source_simulation_sha256
               != dict(run.calibration.source_hashes).get("engine/simulation.xml")):
        raise ValueError("joint XVA run differs from the pinned MinimalSetup source contract")

    from ingot.simulation.lgm import parameter_fingerprint

    dates = tuple(run.paths.grid.calendar_dates)
    identity = run.paths.identity
    if (dates != (ASOF, *run.observation_dates)
            or dates[-1] != max(dates)
            or any(a >= b for a, b in zip(dates, dates[1:]))
            or run.paths.grid.model_clock != "Actual/Actual (ISDA)"
            or identity.measure != "LGM" or identity.base_currency != "EUR"
            or identity.measure_currency != "EUR"
            or identity.clock_reference_date != ASOF
            or identity.day_counter != run.paths.grid.model_clock
            or len(identity.path_ids) != run.paths.eur_state.shape[1]
            or run.paths.source_factor_order != ("IR:EUR", "IR:GBP", "FX:GBPEUR")
            or run.paths.eur_parameter_fingerprint
               != parameter_fingerprint(run.calibration.eur_params)
            or run.paths.calibration_fingerprint != run.calibration.fit_fingerprint
            or run.paths.source_simulation_sha256
               != dict(run.calibration.source_hashes).get("engine/simulation.xml")):
        raise ValueError("joint MinimalSetup path identity, factors, clock, or calibration differ")

    expected_input_hashes = dict(MINIMAL_SETUP_INPUT_SHA256)
    raw_hashes = dict(run.source_input_sha256)
    if raw_hashes != expected_input_hashes:
        raise ValueError("joint MinimalSetup path run is not bound to the exact original raw inputs")
    companion_hashes = dict(run.companion_input_sha256)
    if (set(companion_hashes) != set(raw_hashes)
            or companion_hashes.get("ore.xml")
               != dict(PYTHONORE_CREDIT_INPUT_SHA256)["ore.xml"]
            or any(companion_hashes[name] != digest
                   for name, digest in raw_hashes.items() if name != "ore.xml")):
        raise ValueError("normalized MinimalSetup source view changed files beyond the market selector")
    calibration_sources = dict(run.calibration.source_hashes)
    for namespace, expected in (("engine", raw_hashes),
                                ("pythonore-pin", companion_hashes)):
        for name in ("ore.xml", "simulation.xml", "curveconfig.xml", "conventions.xml",
                     "todaysmarket.xml", "market_20160205_flat.txt"):
            if calibration_sources.get(f"{namespace}/{name}") != expected[name]:
                raise ValueError(f"joint calibration {namespace} source digest differs for {name}")
    eur_sources = dict(run.actual.closure.source_hashes)
    contract_eur_sources = dict(run.contract.eur_source_hashes)
    contract_gbp_sources = dict(run.contract.gbp_fx_source_hashes)
    if (any(eur_sources.get(name) != raw_hashes[name]
            or contract_eur_sources.get(name) != raw_hashes[name]
            or contract_gbp_sources.get(name) != companion_hashes[name]
            for name in ("curveconfig.xml", "conventions.xml", "todaysmarket.xml",
                         "market_20160205_flat.txt"))):
        raise ValueError("MinimalSetup trade and EUR/GBP market source digests differ")
    from ingot.curve_views import curve_fingerprint
    eur_times = tuple(run.actual.discount.source.time_from_date(day) for day in dates)
    gbp_times = tuple(run.calibration.gbp_curve.time_from_date(day) for day in dates)
    if (run.paths.eur_curve_fingerprint
            != curve_fingerprint(run.actual.discount.source, dates, eur_times)
            or run.paths.eur_curve_fingerprint
            != curve_fingerprint(run.calibration.eur_curve, dates, eur_times)
            or run.paths.gbp_curve_fingerprint
            != curve_fingerprint(run.calibration.gbp_curve, dates, gbp_times)):
        raise ValueError("joint EUR/GBP scenario curves differ from their source-bound inputs")
    credit_curve = MinimalSetupCreditCurves(run.credit_market, dates, source)
    sampled_credit = credit_curve.values
    credit = CreditInputs(
        dates, sampled_credit.counterparty_survival, sampled_credit.own_survival,
        sampled_credit.counterparty_recovery, sampled_credit.own_recovery,
        identity.day_counter, sampled_credit.provenance)
    discount = MinimalSetupDiscountFactors(run.credit_market, dates, source)

    marks = run.portfolio_cube.marks
    expected_marks = tuple(
        tuple(float(run.raw_marks_eur[date_index, path_index])
              for date_index in range(len(dates)))
        for path_index in range(len(identity.path_ids)))
    if (marks.identity != identity or marks.dates != dates
            or marks.trade_ids != (source.trade_id,) or marks.path_ids != identity.path_ids
            or marks.currency != "EUR" or marks.clock_id != identity.day_counter
            or marks.marks != (expected_marks,)
            or run.portfolio_cube.assignments != NettingAssignments(
                (source.trade_id,), (source.netting_set,))
            or run.portfolio_cube.ordinary_t0 != (run.contract.npv,)
            or not all(value == run.contract.npv for value in run.raw_marks_eur[0])):
        raise ValueError("joint MinimalSetup raw marks or one-trade netting cube were altered")

    numeraires = numeraire_paths_from_date_path(
        dates, run.numeraires_eur, clock_id=identity.day_counter, identity=identity)
    cube = run.portfolio_cube.deflated(numeraires, view="ordinary_overlay")
    if cube.values[0][0][0] != run.contract.npv:
        raise ValueError("ordinary and pathwise MinimalSetup NPV differ at t0")
    return _postprocess_components(
        cube, credit, discount.dates, discount.values, source=source,
        path_cube_sha256=_path_cube_sha256(cube),
        credit_market_sha256=credit_curve.market_sha256,
        run_id=identity.run_id,
        simulation_t0_npv=float(run.raw_marks_eur[0, 0]),
    )


def render_minimal_setup_joint_cubes(
    cube: DiscountedMarkCube,
    *,
    netting_set: str = "CPTY_A",
    source_npv_marks: np.ndarray | None = None,
    source_numeraires: np.ndarray | None = None,
) -> tuple[str, str]:
    """Render ORE `rawcube.csv` and `netcube.csv` schemas for one trade.

    ORE's raw cube report contains already-numeraire-deflated marks. T0 is
    written once with sample zero; future sample numbers are one-based.
    """
    if (not isinstance(cube, DiscountedMarkCube)
            or cube.trade_ids != (MINIMAL_SETUP_SOURCE.trade_id,)
            or cube.currency != "EUR" or cube.identity.measure != "LGM"
            or cube.identity.base_currency != "EUR"
            or cube.identity.measure_currency != "EUR"
            or cube.identity.clock_reference_date != ASOF or cube.dates[0] != ASOF
            or cube.path_ids != tuple(range(len(cube.path_ids)))
            or not netting_set):
        raise ValueError("one source-bound EUR MinimalSetup discounted cube is required")
    header = ("#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value")
    trade_id = MINIMAL_SETUP_SOURCE.trade_id
    npaths = len(cube.path_ids)
    if (source_npv_marks is None) != (source_numeraires is None):
        raise ValueError("source NPV marks and numeraires must be supplied together")
    if source_npv_marks is None:
        serialized_values = np.asarray(cube.values[0], dtype=float)
    else:
        marks = np.asarray(source_npv_marks, dtype=float)
        numeraires = np.asarray(source_numeraires, dtype=float)
        expected_shape = (npaths, len(cube.dates))
        if (marks.shape != expected_shape or numeraires.shape != expected_shape
                or not np.isfinite(marks).all() or not np.isfinite(numeraires).all()
                or np.any(numeraires <= 0)):
            raise ValueError("source NPV cube and numeraire arrays have incorrect shape or values")
        # The valuation calculator divides by the numeraire before storing in
        # ORE's shared NPVCube. SaveCube writes that value at float precision,
        # and ReportWriter writes the same value at four decimal places.
        serialized_values = np.asarray(marks / numeraires, dtype=np.float32).astype(float)
        # ORE stores t0 in a separate double vector; it is also already in
        # cube units, with N(0)=1.
        serialized_values[:, 0] = marks[:, 0] / numeraires[:, 0]
    t0_values = tuple(float(path[0]) for path in serialized_values)
    if not t0_values or any(value != t0_values[0] for value in t0_values):
        raise ValueError("MinimalSetup cube t0 must be path independent")

    def write_rows(rows) -> str:
        stream = StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for identifier, label, date_index, day, sample, depth, value in rows:
            writer.writerow((identifier, label, date_index, day, sample, depth,
                             f"{float(value):.4f}"))
        return stream.getvalue()

    raw_rows = [(trade_id, netting_set, 0, ASOF.isoformat(), 0, 0, t0_values[0])]
    for date_index, day in enumerate(cube.dates[1:], start=1):
        raw_rows.extend((trade_id, netting_set, date_index, day.isoformat(), path + 1,
                         0, serialized_values[path][date_index])
                        for path in range(npaths))
    net_rows = [(netting_set, "", 0, ASOF.isoformat(), 0, 0, t0_values[0])]
    for date_index, day in enumerate(cube.dates[1:], start=1):
        net_rows.extend((netting_set, "", date_index, day.isoformat(), path + 1,
                         0, sum(serialized_values[path][date_index]
                                for _ in range(len(cube.trade_ids)))
                         ) for path in range(npaths))
    return write_rows(raw_rows), write_rows(net_rows)
