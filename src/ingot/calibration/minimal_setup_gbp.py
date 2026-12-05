"""Pinned MinimalSetup GBP normal-swaption market targets, priced with QuantLib."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.calibration.swaption import bachelier_price
from ingot.market.minimal_setup_gbp_fx import build_minimal_setup_gbp_fx_closure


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
    observation_id: str
    observation: float
    surface: str
    source_hashes: tuple[tuple[str, str], ...]
    discount_role: str = "Yield/GBP/GBP1D"
    projection_role: str = "Yield/GBP/GBP6M"
    model_scope: str = "QuantLib market targets only; INGOT LGM compiler is EUR-only"


def build_minimal_gbp_swaption_basket(source_input: str | Path) -> MinimalGbpSwaptionBasket:
    """Resolve GBP's constant ATM normal surface and all configured basket points.

    The existing pinned GBP zero-curve closure validates its five raw source
    files. This function additionally validates simulation and GBP swaption
    selectors before evaluating the surface on dated QL swaption helpers.
    """
    root = Path(source_input)
    closure = build_minimal_setup_gbp_fx_closure(root)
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
    finally:
        ql.Settings.instance().evaluationDate = original
        if original_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
    return MinimalGbpSwaptionBasket(tuple(targets), observation_id, observation,
        "QuantLib ConstantSwaptionVolatility normal ATM",
        closure.source_hashes + (("simulation.xml", sha256(simulation_bytes).hexdigest()),))
