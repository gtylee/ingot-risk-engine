"""Bounded diagnostic valuation of the unchanged original MinimalSetup swap."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import fsum
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import _parse_portfolio
from ingot.errors import UnsupportedInputError
from ingot.domain import Swap
from ingot.adapters.minimal_setup_market import build_minimal_setup_eur_closure
from ingot.adapters.minimal_setup_market import build_minimal_setup_gbp_fx_closure


_PORTFOLIO_SHA256 = "2be22ae603855aad976c04e9e45ccee473c7e9a17a78f0c70679f9bf32fe976e"
_PRICING_ENGINE_SHA256 = "f9b9a6e13cd853c38dc2badf83af764134eee8ed8c791ca4daa3c5e77c5a64ba"


@dataclass(frozen=True, slots=True)
class MinimalSetupCouponRow:
    trade_id: str
    leg_no: int
    cashflow_no: int
    payment_date: date
    accrual_start: date
    accrual_end: date
    fixing_date: date | None
    fixing_value_date: date | None
    fixing_end_date: date | None
    index_maturity_date: date | None
    index_fixing: float | None
    accrual: float
    rate: float
    signed_amount: float
    discount_factor: float
    present_value: float


@dataclass(frozen=True, slots=True)
class MinimalSetupPortfolioDiagnostic:
    trade_id: str
    asof: date
    currency: str
    npv: float
    rows: tuple[MinimalSetupCouponRow, ...]
    coupon_projection: str
    eur_source_hashes: tuple[tuple[str, str], ...]
    gbp_fx_source_hashes: tuple[tuple[str, str], ...]
    portfolio_sha256: str
    pricing_engine_sha256: str
    gbp_per_eur: float


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _schedule(leg) -> ql.Schedule:
    if (leg.calendar != "TARGET" or leg.convention != "MF"
            or leg.term_convention != "MF" or leg.day_count != "A360"
            or leg.tenor not in {"1Y", "6M"}):
        raise UnsupportedInputError("MinimalSetup requires TARGET/MF, A360, annual fixed and semiannual floating schedules")
    return ql.Schedule(_ql_date(leg.start), _ql_date(leg.end),
                       ql.Period(leg.tenor), ql.TARGET(),
                       ql.ModifiedFollowing, ql.ModifiedFollowing,
                       ql.DateGeneration.Forward, False)


def _ibor_projection_dates(index: ql.IborIndex, fixing_date: ql.Date,
                           accrual_end: ql.Date, coupon_fixing_days: int,
                           coupon_projection: str) -> tuple[ql.Date, ql.Date, ql.Date]:
    """QuantLib IborCouponPricer date algorithm, including distinct coupon lag."""
    calendar = index.fixingCalendar()
    value = calendar.advance(fixing_date, index.fixingDays(), ql.Days)
    maturity = index.maturityDate(value)
    if coupon_projection == "indexed":
        projection_end = maturity
    elif coupon_projection == "at_par":
        next_fixing = calendar.advance(accrual_end, -coupon_fixing_days, ql.Days)
        projection_end = max(calendar.advance(next_fixing, index.fixingDays(), ql.Days),
                             value + 1)
    else:
        raise ValueError("coupon_projection must be at_par or indexed")
    return value, projection_end, maturity


def _selected_source_files(root: Path) -> tuple[Path, Path]:
    setup = ET.fromstring((root / "ore.xml").read_bytes())
    for name, expected in (("portfolioFile", "portfolio_swap.xml"),
                           ("pricingEnginesFile", "pricingengine.xml")):
        found = setup.findall(f"./Setup/Parameter[@name='{name}']")
        if len(found) != 1 or (found[0].text or "").strip() != expected:
            raise UnsupportedInputError(f"MinimalSetup {name} must select {expected}")
    portfolio = root / "portfolio_swap.xml"
    engine = root / "pricingengine.xml"
    for path in (portfolio, engine):
        if path.is_symlink() or not path.is_file():
            raise UnsupportedInputError(f"MinimalSetup {path.name} must be a regular source file")
    if sha256(portfolio.read_bytes()).hexdigest() != _PORTFOLIO_SHA256:
        raise UnsupportedInputError("MinimalSetup portfolio differs from pinned source")
    engine_bytes = engine.read_bytes()
    if sha256(engine_bytes).hexdigest() != _PRICING_ENGINE_SHA256:
        raise UnsupportedInputError("MinimalSetup pricing engine differs from pinned source")
    configured = ET.fromstring(engine_bytes)
    products = configured.findall("./Product[@type='Swap']")
    if (configured.tag != "PricingEngines" or len(products) != 1
            or [(child.tag, (child.text or "").strip()) for child in products[0]] != [
                ("Model", "DiscountedCashflows"), ("ModelParameters", ""),
                ("Engine", "DiscountingSwapEngine"), ("EngineParameters", "")]):
        raise UnsupportedInputError("MinimalSetup Swap requires DiscountedCashflows/DiscountingSwapEngine")
    return portfolio, engine


def value_original_minimal_setup_portfolio(
    native_input: Path, pythonore_input: Path, *,
    coupon_projection: str = "at_par",
) -> MinimalSetupPortfolioDiagnostic:
    """Value original Swap_20y with source-bound curves; no report/XVA routing.

    The EUR closure is pinned to native ORE's ``libor`` selector and the GBP/FX
    closure to PythonORE's ``default`` selector. ORE resolves the former to
    ``default``; the shared market files and portfolio must be byte identical.
    """
    if coupon_projection not in {"at_par", "indexed"}:
        raise ValueError("coupon_projection must be at_par or indexed")
    native_input, pythonore_input = Path(native_input), Path(pythonore_input)
    eur = build_minimal_setup_eur_closure(native_input)
    gbp_fx = build_minimal_setup_gbp_fx_closure(pythonore_input)
    if eur.snapshot.asof != gbp_fx.asof:
        raise UnsupportedInputError("MinimalSetup EUR and GBP/FX source dates differ")
    eur_hashes, gbp_hashes = dict(eur.source_hashes), dict(gbp_fx.source_hashes)
    shared = set(eur_hashes) & set(gbp_hashes) - {"ore.xml"}
    if any(eur_hashes[name] != gbp_hashes[name] for name in shared):
        raise UnsupportedInputError("MinimalSetup EUR and GBP/FX source market files differ")
    native_portfolio, _ = _selected_source_files(native_input)
    _selected_source_files(pythonore_input)
    trades = _parse_portfolio(native_portfolio)
    if len(trades) != 1 or not isinstance(trades[0], Swap):
        raise UnsupportedInputError("MinimalSetup diagnostic supports exactly one vanilla swap")
    swap = trades[0]
    if (swap.trade_id != "Swap_20y" or len(swap.legs) != 2
            or tuple(leg.leg_type for leg in swap.legs) != ("fixed", "float")
            or any(leg.currency != "EUR" for leg in swap.legs)
            or swap.legs[1].index != "EUR-EURIBOR-6M"
            or swap.legs[1].fixing_days != 2):
        raise UnsupportedInputError("MinimalSetup diagnostic supports original EUR fixed/Euribor-6M swap terms only")
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_mode = ql.IborCoupon.usingAtParCoupons()
    rows: list[MinimalSetupCouponRow] = []
    try:
        settings.evaluationDate = _ql_date(eur.snapshot.asof)
        if coupon_projection == "at_par":
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        index = ql.Euribor6M(ql.YieldTermStructureHandle(
            eur.market.forwarding_curves["EUR-EURIBOR-6M"]))
        discount = eur.market.discount_curves["EUR"]
        for leg_no, leg in enumerate(swap.legs):
            schedule = _schedule(leg)
            for cashflow_no in range(1, len(schedule)):
                start, end = schedule[cashflow_no - 1], schedule[cashflow_no]
                if leg.leg_type == "fixed":
                    coupon = ql.FixedRateCoupon(end, leg.notional, leg.fixed_rate,
                                                ql.Actual360(), start, end)
                    fixing_date = value_date = fixing_end = maturity = fixing = None
                else:
                    coupon = ql.IborCoupon(end, leg.notional, start, end,
                                           leg.fixing_days, index, 1.0, leg.spread,
                                           dayCounter=ql.Actual360())
                    ql.setCouponPricer(ql.Leg([coupon]), ql.BlackIborCouponPricer())
                    fixing_date = _date(coupon.fixingDate())
                    value, end_q, maturity_q = _ibor_projection_dates(
                        index, coupon.fixingDate(), end, leg.fixing_days,
                        coupon_projection)
                    value_date = _date(value)
                    fixing_end = _date(end_q)
                    maturity = _date(maturity_q)
                    fixing = coupon.indexFixing()
                if end <= settings.evaluationDate:
                    continue
                factor = discount.discount(end)
                signed = (-1.0 if leg.payer else 1.0) * coupon.amount()
                rows.append(MinimalSetupCouponRow(
                    swap.trade_id, leg_no, cashflow_no, _date(end), _date(start),
                    _date(end), fixing_date, value_date, fixing_end, maturity,
                    fixing, coupon.accrualPeriod(), coupon.rate(), signed,
                    factor, signed * factor))
    finally:
        settings.evaluationDate = old_date
        if old_mode:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
    ledger = tuple(rows)
    return MinimalSetupPortfolioDiagnostic(
        swap.trade_id, eur.snapshot.asof, "EUR", fsum(row.present_value for row in ledger),
        ledger, coupon_projection, eur.source_hashes, gbp_fx.source_hashes,
        _PORTFOLIO_SHA256, _PRICING_ENGINE_SHA256, gbp_fx.gbp_per_eur)


__all__ = ["MinimalSetupCouponRow", "MinimalSetupPortfolioDiagnostic",
           "value_original_minimal_setup_portfolio"]
