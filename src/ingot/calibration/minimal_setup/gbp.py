"""Pinned MinimalSetup GBP normal-swaption market targets, priced with QuantLib."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.calibration.lgm.swaption import bachelier_price, source_curve_digest
from ingot.calibration.lgm import calibrate_lgm, price_swaption_diagnostics
from ingot.calibration.lgm.types import (FixedSchedule, FloatingCoupon, SwaptionConvention,
                                     SwaptionInstrument, SwaptionModelProfile, SwaptionQuote,
                                     LGMCalibrationSpec, CalibrationResult)
from ingot.curve_views import ContinuousCurveView
from ingot.market.minimal_setup_gbp_fx import build_minimal_setup_gbp_fx_closure
from ingot.simulation.lgm import LGMParams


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
    observation_id: str
    observation: float
    surface: str
    source_hashes: tuple[tuple[str, str], ...]
    discount_role: str = "Yield/GBP/GBP1D"
    projection_role: str = "Yield/GBP/GBP6M"
    model_scope: str = "QuantLib market targets and explicit GBP INGOT conditional-coupon instruments"


@dataclass(frozen=True, slots=True)
class MinimalGbpIngotFit:
    result: CalibrationResult
    repricing_residuals: tuple[float, ...]
    model_scope: str = "INGOT ACT/365F conditional at-par; ORE proRata engine parity excluded"


def build_minimal_gbp_swaption_basket(source_input: str | Path) -> MinimalGbpSwaptionBasket:
    """Resolve GBP's constant ATM normal surface and all configured basket points.

    The existing pinned GBP zero-curve closure validates its five raw source
    files. This function additionally validates simulation and GBP swaption
    selectors before evaluating the surface on dated QL swaption helpers.
    """
    root = Path(source_input)
    closure = build_minimal_setup_gbp_fx_closure(root)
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
    simulation_file = root / "simulation.xml"
    if simulation_file.is_symlink() or not simulation_file.is_file():
        raise ValueError("regular MinimalSetup simulation.xml is required")
    simulation_bytes = simulation_file.read_bytes()
    simulation = ET.fromstring(simulation_bytes)
    def require(node: ET.Element, path: str, expected: str) -> None:
        found = node.findall(path)
        if len(found) != 1 or (found[0].text or "").strip() != expected:
            raise ValueError(f"GBP calibration requires {path}={expected}")
    require(simulation, "./CrossAssetModel/DomesticCcy", "EUR")
    currencies = tuple((n.text or "").strip() for n in simulation.findall("./CrossAssetModel/Currencies/Currency"))
    if currencies != ("EUR", "GBP"):
        raise ValueError("MinimalSetup simulation currency set differs")
    if simulation.find("./CrossAssetModel/InterestRateModels/LGM[@ccy='GBP']") is not None:
        raise ValueError("explicit GBP LGM override needs separate convention resolution")
    lgm = simulation.find("./CrossAssetModel/InterestRateModels/LGM[@ccy='default']")
    if lgm is None:
        raise ValueError("default GBP LGM configuration is missing")
    for path, expected in (("./CalibrationType", "Bootstrap"),
                           ("./Volatility/Calibrate", "Y"),
                           ("./Volatility/VolatilityType", "Hagan"),
                           ("./Volatility/ParamType", "Piecewise"),
                           ("./Reversion/Calibrate", "N"),
                           ("./Reversion/ReversionType", "HullWhite"),
                           ("./Reversion/ParamType", "Constant"),
                           ("./Reversion/InitialValue", "0.03"),
                           ("./ParameterTransformation/ShiftHorizon", "0.0"),
                           ("./ParameterTransformation/Scaling", "1.0")):
        require(lgm, path, expected)
    if (lgm.findtext("./Reversion/TimeGrid") or "").strip():
        raise ValueError("constant GBP reversion needs an empty TimeGrid")
    if (tuple(float(x.strip()) for x in lgm.findtext("./Volatility/TimeGrid", "").split(",") if x.strip())
            != (1., 2., 3., 4., 5., 7., 10.)
            or tuple(float(x.strip()) for x in lgm.findtext("./Volatility/InitialValue", "").split(",") if x.strip())
            != (.01,) * 8):
        raise ValueError("default GBP LGM volatility grid or initial alpha differs")
    def tenors(path: str) -> tuple[str, ...]:
        value = lgm.findtext(path)
        if value is None:
            raise ValueError(f"missing GBP basket {path}")
        return tuple(s.strip() for s in value.split(","))
    expiries, terms = tenors("./CalibrationSwaptions/Expiries"), tenors("./CalibrationSwaptions/Terms")
    if (len(expiries) != 11 or len(terms) != 11 or not all(expiries) or not all(terms)
            or (lgm.findtext("./CalibrationSwaptions/Strikes") or "").strip()):
        raise ValueError("unsupported GBP ATM basket selection")

    files = {name: ET.fromstring((root / name).read_bytes())
             for name in ("todaysmarket.xml", "curveconfig.xml", "conventions.xml")}
    market, config, conventions = (files[n] for n in ("todaysmarket.xml", "curveconfig.xml", "conventions.xml"))
    require(market, "./SwaptionVolatilities[@id='default']/SwaptionVolatility[@currency='GBP']",
            "SwaptionVolatility/GBP/GBP_SWPTN")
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
    lines = (root / "market_20160205_flat.txt").read_text().splitlines()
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
                value_date = coupon_index.valueDate(fixing)
                maturity = coupon_index.maturityDate(value_date)
                float_schedule.append(FloatingCoupon(
                    pydate(coupon.accrualStartDate()), pydate(coupon.accrualEndDate()),
                    pydate(fixing), pydate(value_date), pydate(maturity),
                    pydate(coupon.date()), float(coupon.accrualPeriod()),
                    float(coupon_index.dayCounter().yearFraction(value_date, maturity))))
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
                                                       c.index_maturity_date, c.accrual_end)),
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
        discount_view, projection_view, observation_id, observation,
        "QuantLib ConstantSwaptionVolatility normal ATM",
        closure.source_hashes + (("simulation.xml", sha256(simulation_bytes).hexdigest()),))


def fit_minimal_gbp_ingot_lgm(basket: MinimalGbpSwaptionBasket, *, max_alpha: float,
                              quadrature_order: int = 32, bracket_steps: int = 40) -> MinimalGbpIngotFit:
    """Fit only INGOT's conditional GBP model to the resolved market premiums."""
    if (not isinstance(basket, MinimalGbpSwaptionBasket) or len(basket.instruments) != 11
            or len(basket.targets) != 11):
        raise ValueError("resolved eleven-point GBP basket is required")
    if any(inst.convention.profile.currency != "GBP" or inst.convention.coupon_projection != "at_par"
           or inst.convention.floating_frequency != ("3M" if target.swap_index == "GBP-CMS-1Y" else "6M")
           or inst.quote.expiry != target.expiry or abs(inst.target_price - target.price) > 1e-15
           for inst, target in zip(basket.instruments, basket.targets)):
        raise ValueError("GBP instrument currency, projection, or index selection differs")
    asof = basket.instruments[0].asof
    spec = LGMCalibrationSpec(asof, .03, "ACT/365F", source_curve_digest(basket.discount_curve),
        max_alpha=max_alpha, quadrature_order=quadrature_order, bracket_steps=bracket_steps,
        projection_curve_digest=source_curve_digest(basket.projection_curve))
    result = calibrate_lgm(basket.instruments, spec, basket.discount_curve,
                           projection_curve=basket.projection_curve)
    if not result.success:
        raise ArithmeticError(f"INGOT GBP LGM calibration failed: {result.status}")
    params = LGMParams(result.alpha_times, result.alpha_values, (), (result.kappa,),
        model_reference_date=asof, model_day_counter="ACT/365F", provenance="gbp-market-reprice")
    residuals = tuple(price_swaption_diagnostics(inst, asof, basket.discount_curve, params,
        quadrature_order=quadrature_order, projection_curve=basket.projection_curve).price
        - inst.target_price for inst in basket.instruments)
    if max(abs(x) for x in residuals) > 1e-8:
        raise ArithmeticError("independent GBP LGM reprice exceeds 1e-8 unit price")
    return MinimalGbpIngotFit(result, residuals)


for _value in (GbpSwaptionTarget, MinimalGbpSwaptionBasket, MinimalGbpIngotFit,
               build_minimal_gbp_swaption_basket, fit_minimal_gbp_ingot_lgm):
    _value.__module__ = __name__
