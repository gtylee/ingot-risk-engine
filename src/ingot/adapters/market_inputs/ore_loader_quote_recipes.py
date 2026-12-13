"""Quote selector recipes from the selected ORE curve configuration objects.

These are loader names, not calibration recipes. Unrepresented configuration
variants leave the market snapshot unpublished rather than shortening it.
"""
from __future__ import annotations

from itertools import product
from xml.etree import ElementTree as ET

from ingot.adapters.ore_equity_source_xml import source_boolean
from ingot.adapters.market_inputs.ore_loader_quote_keys import quote_selector


_VOL_TYPES = {"Normal": "RATE_NVOL", "Lognormal": "RATE_LNVOL", "ShiftedLognormal": "RATE_SLNVOL"}
_SEGMENTS = frozenset({
    "Direct", "Simple", "AverageOIS", "TenorBasis", "CrossCurrency", "ZeroSpread", "FittedBond",
    "YieldPlusDefault", "WeightedAverage", "DiscountRatio", "IborFallback", "BondYieldShifted",
})


def _node(root: ET.Element, path: str) -> ET.Element | None:
    nodes = root.findall(path)
    if len(nodes) > 1:
        raise ValueError(f"ambiguous ORE loader curve field {path!r}")
    return nodes[0] if nodes else None


def _get(root: ET.Element, path: str, *, default: str = "") -> str:
    node = _node(root, path)
    if node is None:
        return default
    if len(node) or node.attrib:
        raise ValueError(f"ORE loader curve field {path!r} must be text")
    return (node.text or "").strip()


def _seq(root: ET.Element, path: str, *, required: bool = True) -> tuple[str, ...]:
    raw = _get(root, path)
    values = tuple(item.strip() for item in raw.split(",")) if raw else ()
    if (required and not values) or not all(values) or len(set(values)) != len(values):
        raise ValueError(f"unrepresented ORE loader quote axis {path!r}")
    return values


def _required(root: ET.Element, path: str, *, default: str = "") -> str:
    value = _get(root, path, default=default)
    if not value:
        raise ValueError(f"missing ORE loader curve field {path!r}")
    return value


def _scope(root: ET.Element, fields: str) -> None:
    allowed = set(fields.split()) | {"CurveId", "CurveDescription"}
    extra = {node.tag for node in root} - allowed
    if root.attrib or extra:
        raise ValueError(f"unrepresented ORE loader {root.tag} fields {sorted(extra)}")


def _vol(root: ET.Element, field: str = "VolatilityType") -> str:
    value = _required(root, field)
    if value not in _VOL_TYPES:
        raise ValueError(f"unrepresented ORE loader {field} {value!r}")
    return _VOL_TYPES[value]


def _explicit(root: ET.Element, path: str = "Quotes", *, item_name: str = "Quote") -> set[str]:
    parent = _node(root, path)
    if parent is None:
        return set()
    if parent.attrib or (parent.text or "").strip():
        raise ValueError(f"unrepresented ORE loader explicit quote list {path!r}")
    result = set()
    for child in parent:
        if child.tag != item_name or len(child) or set(child.attrib) - {"optional"}:
            raise ValueError(f"unrepresented ORE loader quote declaration in {path!r}")
        if child.get("optional"):
            source_boolean(child.attrib["optional"], "quote optional")
        result.add(quote_selector((child.text or "").strip()))
    return result


def _named(root: ET.Element, *paths: str) -> set[str]:
    quotes = {_get(root, path) for path in paths}
    return {quote_selector(quote) for quote in quotes if quote}


def _yield(root: ET.Element) -> set[str]:
    _scope(root, "Currency DiscountCurve Segments InterpolationMethod InterpolationVariable "
           "Extrapolation ExtrapolationMethod Tolerance YieldCurveDayCounter BootstrapConfig "
           "MixedInterpolationCutoff IborFallbackConfig")
    segments = _node(root, "Segments")
    if segments is None or not len(segments):
        raise ValueError("ORE loader yield curve requires segments")
    result: set[str] = set()
    for segment in segments:
        if segment.tag not in _SEGMENTS or segment.attrib:
            raise ValueError(f"unrepresented ORE loader yield segment {segment.tag!r}")
        if segment.tag == "AverageOIS":
            holder = _node(segment, "Quotes")
            if holder is None or not len(holder):
                raise ValueError("ORE loader AverageOIS requires composite quotes")
            for composite in holder:
                if (composite.tag != "CompositeQuote" or composite.attrib
                        or sorted(item.tag for item in composite) != ["RateQuote", "SpreadQuote"]):
                    raise ValueError("ORE loader AverageOIS quote is not a rate/spread pair")
                result.update(_named(composite, "RateQuote", "SpreadQuote"))
        else:
            result.update(_explicit(segment))
        if segment.tag == "CrossCurrency":
            spot = _required(segment, "SpotRate")
            parts = spot.split("/")
            if len(parts) != 4 or parts[:2] != ["FX", "RATE"]:
                raise ValueError("ORE loader cross-currency segment requires an FX spot quote")
            result.update((spot, f"FX/RATE/{parts[3]}/{parts[2]}"))
    return result


def _credit(root: ET.Element) -> set[str]:
    _scope(root, "Currency Type DiscountCurve DayCounter RecoveryRate Quotes Conventions "
           "BenchmarkCurve SourceCurve Pillars SpotLag Calendar Extrapolation StartDate "
           "AllowNegativeRates ImpliesUnderlyingMandatory RunningSpread")
    result = _explicit(root)
    recovery = _get(root, "RecoveryRate")
    if recovery:
        try:
            float(recovery)
        except ValueError:
            result.add(quote_selector(recovery))
    return result


def _fx_vol(root: ET.Element) -> set[str]:
    dimension = _required(root, "Dimension")
    if dimension != "ATM":
        raise ValueError(f"ORE loader supports ATM FX volatility selectors only, not {dimension!r}")
    _scope(root, "Dimension Expiries FXSpotID FXDomesticCurveID FXForeignCurveID Calendar "
           "DayCounter Conventions SmileInterpolation")
    spot = _required(root, "FXSpotID").split("/")
    if len(spot) != 3 or spot[0] != "FX":
        raise ValueError("ORE loader FX volatility requires an explicit spot spec")
    _, unit, counter = spot
    return {f"FX/RATE/{unit}/{counter}", *(
        f"FX_OPTION/RATE_LNVOL/{unit}/{counter}/{expiry}/ATM" for expiry in _seq(root, "Expiries"))}


def _swaption(root: ET.Element) -> set[str]:
    _scope(root, "Dimension VolatilityType OutputVolatilityType Extrapolation DayCounter Calendar "
           "BusinessDayConvention OptionTenors SwapTenors ShortSwapIndexBase SwapIndexBase "
           "Qualifier QuoteTag Interpolation")
    if _required(root, "Dimension") != "ATM":
        raise ValueError("ORE loader currently supports ATM swaption selectors only")
    qualifier = _get(root, "Qualifier") or _required(root, "SwapIndexBase").split("-")[0]
    tag = _get(root, "QuoteTag")
    axis = qualifier + ("/" + tag if tag else "")
    vol = _vol(root)
    tenors = _seq(root, "SwapTenors")
    result = {f"SWAPTION/{vol}/{axis}/{expiry}/{tenor}/ATM"
              for expiry, tenor in product(_seq(root, "OptionTenors"), tenors)}
    if vol == "RATE_SLNVOL":
        result.update(f"SWAPTION/SHIFT/{axis}/{tenor}" for tenor in tenors)
    return result


def _capfloor(root: ET.Element) -> set[str]:
    _scope(root, "VolatilityType OutputVolatilityType Extrapolation InterpolationMethod IncludeAtm "
           "DayCounter Calendar BusinessDayConvention Tenors Strikes IborIndex DiscountCurve "
           "QuoteIncludesIndexName")
    index = _required(root, "IborIndex")
    parts = index.split("-")
    if len(parts) < 3 or not parts[0] or not parts[-1]:
        raise ValueError("ORE loader cap/floor term index is missing currency or tenor")
    unit, tenor = parts[0], parts[-1]
    ccy = unit + ("/" + index if source_boolean(
        _get(root, "QuoteIncludesIndexName", default="N"), "QuoteIncludesIndexName") else "")
    vol = _vol(root)
    terms = _seq(root, "Tenors")
    result = {f"CAPFLOOR/{vol}/{ccy}/{term}/{tenor}/0/0/{strike}"
              for term, strike in product(terms, _seq(root, "Strikes", required=False))}
    if source_boolean(_get(root, "IncludeAtm", default="N"), "IncludeAtm"):
        result.update(f"CAPFLOOR/{vol}/{ccy}/{term}/{tenor}/1/1/0" for term in terms)
    if vol == "RATE_SLNVOL":
        result.add(f"CAPFLOOR/SHIFT/{ccy}/{tenor}")
    return result


def _inflation_capfloor(root: ET.Element) -> set[str]:
    _scope(root, "Type QuoteType VolatilityType Extrapolation DayCounter Calendar BusinessDayConvention "
           "Tenors CapStrikes FloorStrikes Strikes Index QuoteIndex IndexCurve IndexInterpolated "
           "ObservationLag YieldTermStructure")
    label = _required(root, "Type")
    kind = _required(root, "QuoteType")
    if label not in {"ZC", "YY"} or kind not in {"Price", "Volatility"}:
        raise ValueError("unrepresented ORE loader inflation cap/floor quote type")
    index = _get(root, "QuoteIndex") or _required(root, "Index")
    expiries = _seq(root, "Tenors")
    vol = _vol(root)
    stem = f"{label}_INFLATIONCAPFLOOR"
    strikes = (("C", "CapStrikes"), ("F", "FloorStrikes")) if kind == "Price" else (("F", "Strikes"),)
    quote_type = "PRICE" if kind == "Price" else vol
    result = {f"{stem}/{quote_type}/{index}/{expiry}/{side}/{strike}"
              for side, axis in strikes
              for expiry, strike in product(expiries, _seq(root, axis, required=False))}
    if vol == "RATE_SLNVOL":
        result.update(f"{stem}/SHIFT/{index}/{expiry}" for expiry in expiries)
    return result


def _equity_vol(identity: str, root: ET.Element) -> set[str]:
    _scope(root, "Dimension Currency Expiries Strikes EquityId DayCounter Calendar "
           "Constant Curve VolatilityConfig SolverConfig PreferOutOfTheMoney Report")
    currency = _required(root, "Currency")
    name = _get(root, "EquityId") or identity
    if _get(root, "Dimension") == "ATM" and not any(
            _node(root, path) is not None for path in ("Constant", "Curve", "VolatilityConfig")):
        return {f"EQUITY_OPTION/RATE_LNVOL/{name}/{currency}/{expiry}/ATMF"
                for expiry in _seq(root, "Expiries")}
    return _explicit_vol(root)


def _explicit_vol(root: ET.Element) -> set[str]:
    holder = _node(root, "VolatilityConfig")
    nodes = list(holder) if holder is not None else [x for x in root if x.tag in {"Constant", "Curve"}]
    if (not nodes or any(node.tag not in {"Constant", "Curve"} for node in nodes)
            or holder is not None and (holder.attrib or (holder.text or "").strip())):
        raise ValueError(f"unrepresented ORE loader {root.tag} volatility recipe")
    result = set()
    for node in nodes:
        result.update(_named(node, "Quote") if node.tag == "Constant" else _explicit(node))
    if not result:
        raise ValueError(f"ORE loader {root.tag} volatility recipe has no quote selectors")
    return result


def _commodity_vol(identity: str, root: ET.Element) -> set[str]:
    _scope(root, "Currency DayCounter Calendar Curve Constant VolatilityConfig StrikeSurface "
           "FutureConventions OptionExpiryRollDays PriceCurveId YieldCurveId QuoteSuffix "
           "SolverConfig PreferOutOfTheMoney Report")
    surface = _node(root, "StrikeSurface")
    if surface is None:
        return _explicit_vol(root)
    if any(_node(root, path) is not None for path in ("Curve", "Constant", "VolatilityConfig")):
        raise ValueError("ambiguous ORE loader commodity vol recipes")
    currency = _required(root, "Currency")
    raw_type = _get(surface, "QuoteType", default="RATE_LNVOL")
    quote_type = _VOL_TYPES.get(raw_type, raw_type)
    if quote_type not in (*_VOL_TYPES.values(), "PRICE"):
        raise ValueError("unrepresented ORE loader commodity vol quote type")
    suffix = _get(root, "QuoteSuffix")
    return {f"COMMODITY_OPTION/{quote_type}/{identity}/{currency}/{expiry}/{strike}"
            + (f"/{suffix}" if suffix else "")
            for expiry, strike in product(_seq(surface, "Expiries"), _seq(surface, "Strikes"))}


def quote_selectors(family: str, identity: str, root: ET.Element) -> set[str]:
    """Resolve the exact quote-name selectors for one configured market object."""
    simple = {
        "Yield": _yield, "Default": _credit, "FXVolatility": _fx_vol, "SwaptionVolatility": _swaption,
        "CapFloorVolatility": _capfloor, "InflationCapFloorVolatility": _inflation_capfloor,
    }
    if family in simple:
        return simple[family](root)
    if family == "Inflation":
        _scope(root, "NominalTermStructure Type Quotes Conventions Extrapolation Calendar DayCounter "
               "Lag Frequency BaseRate Tolerance Seasonality")
        return _explicit(root) | _explicit(root, "Seasonality/Factors", item_name="Factor")
    if family == "Equity":
        _scope(root, "Currency ForecastingCurve Type SpotQuote Quotes DayCounter DividendInterpolation")
        return _explicit(root) | _named(root, "SpotQuote")
    if family == "Commodity":
        _scope(root, "Currency SpotQuote Quotes DayCounter InterpolationMethod Extrapolation")
        return _explicit(root) | _named(root, "SpotQuote")
    if family == "Security":
        _scope(root, "SpreadQuote RecoveryRateQuote CPRQuote")
        return _named(root, "SpreadQuote", "RecoveryRateQuote", "CPRQuote")
    if family == "EquityVolatility":
        return _equity_vol(identity, root)
    if family == "CommodityVolatility":
        return _commodity_vol(identity, root)
    if family == "CDSVolatility":
        _scope(root, "Expiries QuoteName Constant Curve VolatilityConfig Calendar DayCounter StrikeType StrikeFactor")
        expiries = _seq(root, "Expiries", required=False)
        if expiries and not any(_node(root, path) is not None for path in ("Constant", "Curve", "VolatilityConfig")):
            name = _get(root, "QuoteName") or identity
            return {f"INDEX_CDS_OPTION/RATE_LNVOL/{name}/{expiry}" for expiry in expiries}
        return _explicit_vol(root)
    if family == "BaseCorrelation":
        _scope(root, "Terms DetachmentPoints SettlementDays Calendar BusinessDayConvention DayCounter "
               "Extrapolate QuoteName QuoteType")
        if _get(root, "QuoteType", default="BASE_CORRELATION") != "BASE_CORRELATION":
            raise ValueError("unrepresented ORE loader base correlation quote type")
        name = _get(root, "QuoteName") or identity
        # The parsed datum is canonical even when the raw line uses CDS_INDEX.
        return {f"INDEX_CDS_TRANCHE/BASE_CORRELATION/{name}/{term}/{detach}"
                for term, detach in product(_seq(root, "Terms"), _seq(root, "DetachmentPoints"))}
    raise ValueError(f"unrepresented ORE loader quote recipe {family!r}")
