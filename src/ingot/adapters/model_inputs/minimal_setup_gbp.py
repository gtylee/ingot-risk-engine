"""Resolve the pinned GBP normal-swaption source into typed model targets."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period

from ingot.adapters.model_inputs.minimal_setup import (
    MinimalSetupRunModelContext, resolve_minimal_setup_lgm_calibration,
)
from ingot.calibration.lgm.swaption import bachelier_price, source_curve_digest
from ingot.calibration.lgm.types import (FixedSchedule, FloatingCoupon, SwaptionConvention,
    SwaptionInstrument, SwaptionModelProfile, SwaptionQuote)
from ingot.calibration.lgm.config import LgmCalibrationConfiguration
from ingot.curve_views import ContinuousCurveView
from ingot.adapters.minimal_setup_market import (
    MinimalSetupRunMarketContext, build_minimal_setup_gbp_fx_closure,
)
from ingot.adapters.minimal_setup_request import MinimalSetupRequest


@dataclass(frozen=True, slots=True)
class GbpSwaptionTarget:
    expiry_tenor: str
    swap_tenor: str
    swap_index: str
    expiry: date
    swap_start: date
    swap_end: date
    fixed_payments: tuple[date, ...]
    floating_payments: tuple[date, ...]
    forward: float
    annuity: float
    normal_volatility: float
    price: float
    independent_price: float


@dataclass(frozen=True, slots=True)
class MinimalGbpSwaptionBasket:
    targets: tuple[GbpSwaptionTarget, ...]
    instruments: tuple[SwaptionInstrument, ...]
    discount_curve: ContinuousCurveView
    projection_curve: ContinuousCurveView
    model_configuration: LgmCalibrationConfiguration
    observation_id: str
    observation: float
    surface: str
    source_hashes: tuple[tuple[str, str], ...]
    curve_binding: str = "curves built from the selected dated source zero-curve quotes"


def build_minimal_gbp_swaption_basket(
    source_input: str | Path | MinimalSetupRequest,
    *, market_context: MinimalSetupRunMarketContext | None = None,
    model_context: MinimalSetupRunModelContext | None = None,
) -> MinimalGbpSwaptionBasket:
    """Resolve GBP's constant ATM normal surface and all configured basket points.

    The existing pinned GBP zero-curve closure validates its five raw source
    files. This function additionally validates simulation and GBP swaption
    selectors before evaluating the surface on dated QL swaption helpers.
    """
    request = source_input if isinstance(source_input, MinimalSetupRequest) else None
    root = request.input_root if request is not None else Path(source_input)
    if request is not None:
        request.validate_source_files()
    if market_context is not None:
        if request is None:
            raise ValueError("run-scoped MinimalSetup market context requires its resolved request")
        market_context.validate(request)
        closure = market_context.role("lgmcalibration").gbp_fx
    else:
        closure = build_minimal_setup_gbp_fx_closure(
            source_input, market_role_name="lgmcalibration")
    asof_date = closure.asof
    def dated_view(label: str, qcurve) -> ContinuousCurveView:
        nodes = tuple((date(d.year(), d.month(), d.dayOfMonth()), float(df))
                      for d, df in qcurve.nodes())
        if len(nodes) != 2 or nodes[0] != (asof_date, 1.0):
            raise ValueError("GBP source zero curve needs two normalized nodes")
        pillar_time = (nodes[1][0] - asof_date).days / 365.0
        slope = log(nodes[1][1]) / pillar_time
        provenance = sha256(repr((label, closure.source_hashes, nodes)).encode()).hexdigest()
        return ContinuousCurveView(asof_date, "ACT/365F", "LogLinearDiscount", 25.0,
            f"minimal-setup:{label}:{provenance}",
            lambda day, ref=asof_date: (day - ref).days / 365.0,
            lambda time, rate=slope: exp(rate * time),
            ((0.0, 1.0), (pillar_time, nodes[1][1])))
    discount_view = dated_view("GBP1D", closure.gbp1d)
    projection_view = dated_view("GBP6M", closure.gbp6m)
    def require(node: ET.Element, path: str, expected: str) -> None:
        found = node.findall(path)
        if len(found) != 1 or (found[0].text or "").strip() != expected:
            raise ValueError(f"GBP calibration requires {path}={expected}")
    model_configuration = resolve_minimal_setup_lgm_calibration(
        source_input, "GBP", discount_view.day_counter,
        model_context=model_context)
    if (len(model_configuration.calibration_expiries) != 11
            or len(model_configuration.calibration_terms) != 11
            or model_configuration.calibration_strikes):
        raise ValueError("eleven-point ATM calibration basket differs")
    expiries = model_configuration.calibration_expiries
    terms = model_configuration.calibration_terms
    simulation_digest = model_configuration.source_simulation_sha256

    read_source = ((lambda name: request.files[name].read_bytes()) if request is not None
                   else (lambda name: (root / name).read_bytes()))
    files = {name: ET.fromstring(read_source(name))
             for name in ("todaysmarket.xml", "curveconfig.xml", "conventions.xml")}
    market, config, conventions = (files[n] for n in ("todaysmarket.xml", "curveconfig.xml", "conventions.xml"))
    require(market, "./SwaptionVolatilities[@id='default']/SwaptionVolatility[@currency='GBP']",
            "SwaptionVolatility/GBP/GBP_SWPTN")
    if request is not None:
        role = request.resolved_market_roles["lgmcalibration"]
        if (role.selected_configuration != "default"
                or role.objects["SwaptionVolatilities"].values.get("GBP")
                   != "SwaptionVolatility/GBP/GBP_SWPTN"
                or role.objects["DiscountingCurves"].values.get("GBP")
                   != "Yield/GBP/GBP1D"
                or role.objects["IndexForwardingCurves"].values.get("GBP-LIBOR-6M")
                   != "Yield/GBP/GBP6M"):
            raise ValueError("GBP swaption source differs from the resolved calibration role")
    for index, convention in (("GBP-CMS-1Y", "GBP-3M-SWAP-CONVENTIONS"),
                              ("GBP-CMS-30Y", "GBP-6M-SWAP-CONVENTIONS")):
        require(market, f"./SwapIndexCurves[@id='default']/SwapIndex[@name='{index}']/Discounting", "GBP-SONIA")
        require(conventions, f"./SwapIndex[Id='{index}']/Conventions", convention)
        swap = conventions.find(f"./Swap[Id='{convention}']")
        if swap is None:
            raise ValueError(f"missing {convention}")
        for path, expected in (("FixedCalendar", "UK"), ("FixedFrequency", "Semiannual"),
                               ("FixedConvention", "MF"), ("FixedDayCounter", "A365"),
                               ("Index", "GBP-LIBOR-3M" if index.endswith("1Y") else "GBP-LIBOR-6M")):
            require(swap, f"./{path}", expected)
    node = config.find("./SwaptionVolatilities/SwaptionVolatility[CurveId='GBP_SWPTN']")
    if node is None:
        raise ValueError("GBP swaption volatility configuration is missing")
    for path, expected in (("Dimension", "ATM"), ("VolatilityType", "Normal"),
                           ("Extrapolation", "Flat"), ("DayCounter", "Actual/365 (Fixed)"),
                           ("Calendar", "UK"), ("BusinessDayConvention", "Following"),
                           ("OptionTenors", "1Y"), ("SwapTenors", "1Y"),
                           ("ShortSwapIndexBase", "GBP-CMS-1Y"),
                           ("SwapIndexBase", "GBP-CMS-30Y")):
        require(node, f"./{path}", expected)

    observation_id = "SWAPTION/RATE_NVOL/GBP/1Y/1Y/ATM"
    market_data = (request.files["market_20160205_flat.txt"].read_bytes()
                   if request is not None else (root / "market_20160205_flat.txt").read_bytes())
    lines = market_data.decode("utf-8").splitlines()
    values = [line.split() for line in lines if line.split()[:2] == ["20160205", observation_id]]
    if len(values) != 1:
        raise ValueError("missing or duplicate GBP normal-vol observation")
    observation = float(values[0][2])
    if not isfinite(observation) or observation <= 0:
        raise ValueError("invalid GBP normal-vol observation")
    asof = ql.Date(5, ql.February, 2016)
    original = ql.Settings.instance().evaluationDate
    original_at_par = ql.IborCoupon.usingAtParCoupons()
    targets = []
    instruments = []
    def pydate(value: ql.Date) -> date:
        return date(value.year(), value.month(), value.dayOfMonth())
    try:
        ql.Settings.instance().evaluationDate = asof
        ql.IborCoupon.createAtParCoupons()
        discount = ql.YieldTermStructureHandle(closure.gbp1d)
        projection = ql.YieldTermStructureHandle(closure.gbp6m)
        surface = ql.ConstantSwaptionVolatility(asof, ql.UnitedKingdom(), ql.Following,
                                                observation, ql.Actual365Fixed(), ql.Normal)
        for expiry_text, term_text in zip(expiries, terms):
            expiry_period, term_period = ql.Period(expiry_text), ql.Period(term_text)
            short = term_period <= ql.Period(1, ql.Years)
            index = ql.GBPLibor(ql.Period(3 if short else 6, ql.Months), projection)
            vol = float(surface.volatility(ql.UnitedKingdom().advance(asof, expiry_period,
                                                                      ql.Following), term_period, 0.0))
            helper = ql.SwaptionHelper(expiry_period, term_period,
                ql.QuoteHandle(ql.SimpleQuote(vol)), index, ql.Period(6, ql.Months),
                ql.Actual365Fixed(), index.dayCounter(), discount,
                ql.BlackCalibrationHelper.PriceError, ql.nullDouble(), 1.0, ql.Normal)
            swap = helper.swaption().underlying()
            annuity = abs(swap.fixedLegBPS()) / 1e-4
            forward = helper.swaptionStrike()
            expiry = pydate(helper.swaptionExpiryDate())
            independent = bachelier_price(forward, forward, vol,
                ql.Actual365Fixed().yearFraction(asof, helper.swaptionExpiryDate()), annuity)
            price = helper.marketValue()
            if abs(price - independent) > 1e-12:
                raise ArithmeticError("GBP QuantLib target and Bachelier repricing differ")
            targets.append(GbpSwaptionTarget(expiry_text, term_text,
                "GBP-CMS-1Y" if short else "GBP-CMS-30Y", expiry,
                pydate(swap.startDate()), pydate(swap.maturityDate()),
                tuple(pydate(c.date()) for c in swap.fixedLeg()),
                tuple(pydate(c.date()) for c in swap.floatingLeg()),
                float(forward), float(annuity), vol, float(price), float(independent)))
            fixed = tuple(ql.as_coupon(c) for c in swap.fixedLeg())
            floating = tuple(ql.as_floating_rate_coupon(c) for c in swap.floatingLeg())
            fixed_schedule = FixedSchedule(
                tuple(pydate(c.accrualStartDate()) for c in fixed),
                tuple(pydate(c.accrualEndDate()) for c in fixed),
                tuple(pydate(c.date()) for c in fixed),
                tuple(float(c.accrualPeriod()) for c in fixed), "ACT/365F")
            float_schedule = []
            for coupon in floating:
                coupon_index = coupon.index()
                fixing = coupon.fixingDate()
                value_date, projection_end, projection_accrual = ql_ibor_coupon_projection_period(
                    coupon_index, fixing, coupon.accrualEndDate(),
                    fixing_days=coupon.fixingDays(), at_par=True,
                )
                maturity = coupon_index.maturityDate(value_date)
                float_schedule.append(FloatingCoupon(
                    pydate(coupon.accrualStartDate()), pydate(coupon.accrualEndDate()),
                    pydate(fixing), pydate(value_date), pydate(maturity),
                    pydate(coupon.date()), float(coupon.accrualPeriod()),
                    float(coupon_index.dayCounter().yearFraction(value_date, maturity)),
                    pydate(projection_end), projection_accrual))
            configured_swap_index = "GBP-CMS-1Y" if short else "GBP-CMS-30Y"
            configured_ibor_index = "GBP-LIBOR-3M" if short else "GBP-LIBOR-6M"
            convention = SwaptionConvention(profile=SwaptionModelProfile(
                "GBP", "UK", configured_swap_index, configured_ibor_index),
                fixed_frequency="6M", business_day_convention="ModifiedFollowing",
                fixed_day_count="ACT/365F", model_day_count="ACT/365F",
                floating_frequency="3M" if short else "6M",
                floating_business_day_convention="ModifiedFollowing",
                floating_payment_convention="ModifiedFollowing",
                floating_day_count="ACT/365F", floating_fixing_days=0,
                coupon_projection="at_par")
            quote = SwaptionQuote(f"GBP-{expiry_text}x{term_text}-ATM", expiry,
                pydate(swap.startDate()), pydate(swap.maturityDate()), float(forward),
                vol, payer=swap.type() == ql.VanillaSwap.Payer,
                provenance=f"pinned-constant-normal:{observation_id}:{expiry_text}x{term_text}",
                volatility_reference_date=asof_date, volatility_day_counter="ACT/365F")
            curve_dates = tuple(sorted({asof_date, expiry, quote.swap_start, quote.swap_end,
                *(c.payment_date for c in float_schedule),
                *(d for c in float_schedule for d in (c.fixing_date, c.value_date,
                                                       c.index_maturity_date,
                                                       c.projection_maturity_date, c.accrual_end)),
                *fixed_schedule.payment_dates}))
            instruments.append(SwaptionInstrument(quote, asof_date, convention,
                source_curve_digest(discount_view), curve_dates,
                tuple(discount_view.discount_date(d) for d in curve_dates),
                fixed_schedule, tuple(float_schedule),
                (expiry - asof_date).days / 365.0,
                (expiry - asof_date).days / 365.0, asof_date, "ACT/365F",
                float(annuity), float(forward), float(forward), float(price),
                source_curve_digest(projection_view),
                tuple(projection_view.discount_date(d) for d in curve_dates)))
    finally:
        ql.Settings.instance().evaluationDate = original
        if original_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
    return MinimalGbpSwaptionBasket(tuple(targets), tuple(instruments),
        discount_view, projection_view, model_configuration, observation_id, observation,
        "QuantLib ConstantSwaptionVolatility normal ATM",
        closure.source_hashes + (("simulation.xml", simulation_digest),))


__all__ = ["GbpSwaptionTarget", "MinimalGbpSwaptionBasket",
           "build_minimal_gbp_swaption_basket"]
