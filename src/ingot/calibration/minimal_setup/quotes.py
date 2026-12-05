"""Bounded, source-grounded EUR quote target from ORE MinimalSetup inputs.

The original simulation basket is not fully quoted by its raw market file.
This module compiles the available 1Y x 1Y quote, without inventing quotes.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.calibration.lgm.swaption import DateDiscountCurve, compile_instrument, normal_vol_from_price, source_curve_digest
from ingot.calibration.lgm.types import SwaptionConvention, SwaptionInstrument, SwaptionModelProfile, SwaptionQuote


@dataclass(frozen=True, slots=True)
class MinimalEurQuoteTarget:
    instrument: SwaptionInstrument
    source_volatility_type: str
    source_volatility: float
    quantlib_target_price: float
    normal_equivalent_volatility: float
    discount_curve_id: str
    projection_curve_id: str
    requested_basket: tuple[tuple[str, str], ...]
    source_hashes: tuple[tuple[str, str], ...]
    short_swap_index: str = "EUR-CMS-1Y"
    long_swap_index: str = "EUR-CMS-30Y"
    curve_binding: str = "caller-supplied; raw zero-curve construction unverified"


@dataclass(frozen=True, slots=True)
class MinimalEurSurfaceBasket:
    """Eleven dated QL Black targets evaluated on one observed constant surface."""
    instruments: tuple[SwaptionInstrument, ...]
    evaluated_points: tuple[tuple[str, str, date, float, float, str], ...]
    observation: MinimalEurQuoteTarget
    surface_type: str = "QuantLib ConstantSwaptionVolatility"

    def __post_init__(self):
        if len(self.instruments)!=len(self.observation.requested_basket) or len(self.evaluated_points)!=len(self.instruments):
            raise ValueError("surface basket must cover every configured point")


def build_minimal_eur_quote_target(input_dir: str | Path, discount_curve: DateDiscountCurve,
                                   projection_curve: DateDiscountCurve) -> MinimalEurQuoteTarget:
    """Compile pinned-style EUR 1Y x 1Y ATM target from caller-supplied curves.

    The caller supplies the two resolved dated curve views because the raw
    `lgmcalibration=libor` selector has no matching market configuration.
    """
    import QuantLib as ql

    root=Path(input_dir)
    names=("ore.xml","simulation.xml","todaysmarket.xml","curveconfig.xml",
           "conventions.xml","market_20160205_flat.txt")
    data={name:(root/name).read_bytes() for name in names}
    hashes=tuple((name,sha256(data[name]).hexdigest()) for name in names)
    xml={name:ET.fromstring(data[name]) for name in names if name.endswith(".xml")}
    def required(node, path, expected=None):
        value=node.findtext(path)
        if value is None or not value.strip() or expected is not None and value.strip()!=expected:
            raise ValueError(f"MinimalSetup requires {path}={expected or 'non-empty'}")
        return value.strip()
    asof=date.fromisoformat(required(xml["ore.xml"],"./Setup/Parameter[@name='asofDate']"))
    required(xml["ore.xml"],"./Markets/Parameter[@name='lgmcalibration']","libor")
    simulation=xml["simulation.xml"]
    required(simulation,"./CrossAssetModel/DomesticCcy","EUR")
    eur_lgm=simulation.find("./CrossAssetModel/InterestRateModels/LGM[@ccy='EUR']")
    if eur_lgm is None: raise ValueError("MinimalSetup EUR LGM node is missing")
    required(eur_lgm,"./CalibrationType","Bootstrap")
    required(eur_lgm,"./Volatility/VolatilityType","Hagan")
    required(eur_lgm,"./Reversion/ReversionType","HullWhite")
    expiries=tuple(x.strip() for x in required(eur_lgm,"./CalibrationSwaptions/Expiries").split(","))
    terms=tuple(x.strip() for x in required(eur_lgm,"./CalibrationSwaptions/Terms").split(","))
    if len(expiries)!=len(terms): raise ValueError("MinimalSetup expiry and term basket lengths differ")
    basket=tuple(zip(expiries,terms))
    if (eur_lgm.findtext("./CalibrationSwaptions/Strikes") or "").strip():
        raise ValueError("MinimalSetup calibration strikes must be empty ATM selections")
    market=xml["todaysmarket.xml"]
    if market.find("./Configuration[@id='libor']") is not None:
        raise ValueError("explicit libor market configuration is unsupported by the default fallback adapter")
    configuration=market.find("./Configuration[@id='default']")
    if configuration is None or {child.tag for child in configuration}!={"DiscountingCurvesId","YieldCurvesId"}:
        raise ValueError("MinimalSetup default market configuration is missing or unsupported")
    required(configuration,"./DiscountingCurvesId","default")
    required(configuration,"./YieldCurvesId","default")
    discount_id=required(market,"./DiscountingCurves[@id='default']/DiscountingCurve[@currency='EUR']","Yield/EUR/EUR1D")
    projection_id=required(market,"./IndexForwardingCurves[@id='default']/Index[@name='EUR-EURIBOR-6M']","Yield/EUR/EUR6M")
    required(market,"./SwaptionVolatilities[@id='default']/SwaptionVolatility[@currency='EUR']",
             "SwaptionVolatility/EUR/EUR_SWPTN")
    vol_node=xml["curveconfig.xml"].find("./SwaptionVolatilities/SwaptionVolatility[CurveId='EUR_SWPTN']")
    if vol_node is None: raise ValueError("MinimalSetup EUR swaption volatility definition is missing")
    required(vol_node,"./VolatilityType","Lognormal")
    required(vol_node,"./Dimension","ATM")
    required(vol_node,"./Extrapolation","Flat")
    required(vol_node,"./DayCounter","Actual/365 (Fixed)")
    required(vol_node,"./Calendar","TARGET")
    required(vol_node,"./BusinessDayConvention","Following")
    required(vol_node,"./OptionTenors","1Y")
    required(vol_node,"./SwapTenors","1Y")
    required(vol_node,"./ShortSwapIndexBase","EUR-CMS-1Y")
    required(vol_node,"./SwapIndexBase","EUR-CMS-30Y")
    for index_name in ("EUR-CMS-1Y","EUR-CMS-30Y"):
        swap_index=xml["conventions.xml"].find(f"./SwapIndex[Id='{index_name}']")
        if swap_index is None: raise ValueError(f"MinimalSetup swap index {index_name} is missing")
        required(swap_index,"./Conventions","EUR-6M-SWAP-CONVENTIONS")
        market_index=market.find(f"./SwapIndexCurves[@id='default']/SwapIndex[@name='{index_name}']")
        if market_index is None: raise ValueError(f"MinimalSetup market swap index {index_name} is missing")
        required(market_index,"./Discounting","EUR-EONIA")
    required(market,"./IndexForwardingCurves[@id='default']/Index[@name='EUR-EONIA']","Yield/EUR/EUR1D")
    swap=xml["conventions.xml"].find("./Swap[Id='EUR-6M-SWAP-CONVENTIONS']")
    if swap is None: raise ValueError("MinimalSetup EUR six-month swap convention is missing")
    for field,value in (("FixedCalendar","TARGET"),("FixedFrequency","Annual"),
                        ("FixedConvention","MF"),("FixedDayCounter","A365"),
                        ("Index","EUR-EURIBOR-6M")):
        required(swap,f"./{field}",value)
    if discount_curve.reference_date!=asof or projection_curve.reference_date!=asof:
        raise ValueError("caller-supplied curves must share the raw as-of date")
    source_curve_digest(discount_curve);source_curve_digest(projection_curve)
    market_quotes={}
    for line in data["market_20160205_flat.txt"].decode("utf-8").splitlines():
        parts=line.strip().split()
        if len(parts)==3 and parts[1].startswith("SWAPTION/"):
            if parts[1] in market_quotes: raise ValueError("duplicate MinimalSetup swaption quote")
            market_quotes[parts[1]]=(parts[0],float(parts[2]))
    key="SWAPTION/RATE_LNVOL/EUR/1Y/1Y/ATM"
    if key not in market_quotes: raise ValueError("missing raw EUR 1Y x 1Y lognormal ATM quote")
    quote_date,vol=market_quotes[key]
    if quote_date!=asof.strftime("%Y%m%d") or not 0<vol<10:
        raise ValueError("raw EUR swaption quote date or volatility is invalid")
    calendar=ql.TARGET(); q_asof=ql.Date(asof.day,asof.month,asof.year)
    expiry=calendar.advance(q_asof,ql.Period(1,ql.Years),ql.Following)
    start=calendar.advance(expiry,2,ql.Days,ql.Following)
    end=calendar.advance(start,ql.Period(1,ql.Years),ql.ModifiedFollowing)
    def pydate(value): return date(value.year(),value.month(),value.dayOfMonth())
    convention=SwaptionConvention(profile=SwaptionModelProfile("EUR", "TARGET", "EUR-CMS-1Y", "EUR-EURIBOR-6M"),
                                  fixed_frequency="1Y",fixed_day_count="ACT/365F",
                                  floating_frequency="6M",floating_day_count="ACT/360",
                                  model_day_count="ACT/365F",smile_policy="atm_only",
                                  coupon_projection="at_par")
    provisional=SwaptionQuote(key,pydate(expiry),pydate(start),pydate(end),None,0.,
                              volatility_day_counter="ACT/365F",provenance=f"raw:{hashes[-1][1]}:{key}")
    resolved=compile_instrument(provisional,asof,discount_curve,convention,
                                projection_curve=projection_curve)
    forward=resolved.forward
    if forward<=0: raise ValueError("lognormal Black target requires a positive forward")
    target=ql.blackFormula(ql.Option.Call,forward,forward,vol*sqrt(resolved.quote_expiry_time),resolved.annuity)
    normal=normal_vol_from_price(target,forward,forward,resolved.quote_expiry_time,resolved.annuity,True)
    quote=SwaptionQuote(key,pydate(expiry),pydate(start),pydate(end),None,normal,
                        volatility_day_counter="ACT/365F",provenance=provisional.provenance)
    instrument=compile_instrument(quote,asof,discount_curve,convention,projection_curve=projection_curve)
    if abs(instrument.target_price-target)>1e-12:
        raise ArithmeticError("normal-equivalent target does not reprice the QuantLib Black target")
    return MinimalEurQuoteTarget(instrument,"Lognormal",vol,float(target),normal,
                                 discount_id,projection_id,basket,hashes)


def build_minimal_eur_surface_basket(input_dir: str | Path, discount_curve: DateDiscountCurve,
                                     projection_curve: DateDiscountCurve) -> MinimalEurSurfaceBasket:
    """Evaluate all configured EUR points on ORE's one-quote constant vol surface."""
    import QuantLib as ql

    observed=build_minimal_eur_quote_target(input_dir,discount_curve,projection_curve)
    asof=observed.instrument.asof
    q_asof=ql.Date(asof.day,asof.month,asof.year)
    calendar=ql.TARGET()
    surface=ql.ConstantSwaptionVolatility(q_asof,calendar,ql.Following,
                                          observed.source_volatility,ql.Actual365Fixed(),
                                          ql.ShiftedLognormal)
    instruments=[]; points=[]
    convention=observed.instrument.convention
    def pydate(value): return date(value.year(),value.month(),value.dayOfMonth())
    for expiry_text,term_text in observed.requested_basket:
        try:
            expiry_period=ql.Period(expiry_text)
            term_period=ql.Period(term_text)
        except Exception as exc:
            raise ValueError("unsupported MinimalSetup calibration tenor") from exc
        expiry=calendar.advance(q_asof,expiry_period,ql.Following)
        start=calendar.advance(expiry,2,ql.Days,ql.Following)
        end=calendar.advance(start,term_period,ql.ModifiedFollowing)
        volatility=float(surface.volatility(expiry,term_period,0.0))
        provisional=SwaptionQuote(f"EUR-{expiry_text}x{term_text}-ATM",pydate(expiry),
                                  pydate(start),pydate(end),None,0.,
                                  volatility_day_counter="ACT/365F",
                                  provenance=f"constant-surface:{observed.instrument.quote.provenance}:{expiry_text}x{term_text}")
        selected_index=(observed.short_swap_index if term_period<=ql.Period(1,ql.Years)
                        else observed.long_swap_index)
        point_convention=SwaptionConvention(profile=SwaptionModelProfile(
            "EUR", "TARGET", selected_index, "EUR-EURIBOR-6M"),
            fixed_frequency=convention.fixed_frequency,
            business_day_convention=convention.business_day_convention,
            fixed_day_count=convention.fixed_day_count,
            model_day_count=convention.model_day_count,
            settlement=convention.settlement,
            smile_policy=convention.smile_policy,
            floating_frequency=convention.floating_frequency,
            floating_business_day_convention=convention.floating_business_day_convention,
            floating_payment_convention=convention.floating_payment_convention,
            floating_day_count=convention.floating_day_count,
            floating_fixing_days=convention.floating_fixing_days,
            coupon_projection=convention.coupon_projection)
        resolved=compile_instrument(provisional,asof,discount_curve,point_convention,
                                    projection_curve=projection_curve)
        if resolved.forward<=0: raise ValueError("lognormal Black target requires a positive basket forward")
        target=float(ql.blackFormula(ql.Option.Call,resolved.forward,resolved.forward,
                                     volatility*sqrt(resolved.quote_expiry_time),resolved.annuity))
        normal=normal_vol_from_price(target,resolved.forward,resolved.forward,
                                      resolved.quote_expiry_time,resolved.annuity,True)
        quote=SwaptionQuote(provisional.quote_id,provisional.expiry,provisional.swap_start,
                            provisional.swap_end,None,normal,provenance=provisional.provenance,
                            volatility_day_counter="ACT/365F")
        instrument=compile_instrument(quote,asof,discount_curve,point_convention,
                                      projection_curve=projection_curve)
        if abs(instrument.target_price-target)>1e-12:
            raise ArithmeticError("basket normal-equivalent price does not match QuantLib Black target")
        instruments.append(instrument)
        points.append((expiry_text,term_text,pydate(expiry),volatility,target,selected_index))
    return MinimalEurSurfaceBasket(tuple(instruments),tuple(points),observed)
