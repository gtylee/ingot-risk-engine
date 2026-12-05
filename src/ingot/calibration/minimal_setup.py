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

from ingot.calibration.swaption import DateDiscountCurve, compile_instrument, normal_vol_from_price, source_curve_digest
from ingot.calibration.types import SwaptionConvention, SwaptionInstrument, SwaptionQuote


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

    @property
    def missing_basket_quotes(self) -> tuple[tuple[str, str], ...]:
        return tuple(pair for pair in self.requested_basket if pair != ("1Y", "1Y"))

    def require_complete_basket(self) -> None:
        if self.missing_basket_quotes:
            raise ValueError(f"MinimalSetup calibration basket lacks raw EUR lognormal quotes: {self.missing_basket_quotes}")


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
    market=xml["todaysmarket.xml"]
    discount_id=required(market,"./DiscountingCurves[@id='default']/DiscountingCurve[@currency='EUR']","Yield/EUR/EUR1D")
    projection_id=required(market,"./IndexForwardingCurves[@id='default']/Index[@name='EUR-EURIBOR-6M']","Yield/EUR/EUR6M")
    vol_node=xml["curveconfig.xml"].find("./SwaptionVolatilities/SwaptionVolatility[CurveId='EUR_SWPTN']")
    if vol_node is None: raise ValueError("MinimalSetup EUR swaption volatility definition is missing")
    required(vol_node,"./VolatilityType","Lognormal")
    required(vol_node,"./DayCounter","Actual/365 (Fixed)")
    required(vol_node,"./Calendar","TARGET")
    required(vol_node,"./BusinessDayConvention","Following")
    required(vol_node,"./OptionTenors","1Y")
    required(vol_node,"./SwapTenors","1Y")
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
    convention=SwaptionConvention(fixed_frequency="1Y",fixed_day_count="ACT/365F",
                                  floating_frequency="6M",floating_day_count="ACT/360",
                                  model_day_count="ACT/365F",smile_policy="atm_only")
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
