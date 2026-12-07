"""Resolve the observed MinimalSetup EUR swaption surface into typed targets."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.calibration.lgm.swaption import DateDiscountCurve
from ingot.calibration.lgm.types import (
    SwaptionConvention,
    SwaptionModelProfile,
    SwaptionQuote,
)
from ingot.calibration.minimal_setup.quotes import (
    SwaptionMarketBasket,
    SwaptionMarketQuote,
    compile_swaption_market_basket,
)
from ingot.adapters.model_inputs.minimal_setup import (
    MinimalSetupRunModelContext,
)
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.adapters.source_binding import bind_source_file


@dataclass(frozen=True, slots=True)
class MinimalSetupResolvedSwaptionBasket:
    """Typed output of source configuration, quote and surface resolution."""

    market_basket: SwaptionMarketBasket
    requested_tenors: tuple[tuple[str, str], ...]
    evaluated_points: tuple[tuple[str, str, date, float, float, str], ...]
    source_quote_id: str
    source_volatility: float
    source_hashes: tuple[tuple[str, str], ...]
    discount_curve_id: str
    projection_curve_id: str
    surface_policy: str
    curve_binding: str = (
        "selected curve roles are read from source config; supplied curve provenance is not source-verified"
    )

    @property
    def instruments(self):
        return self.market_basket.instruments


def _read(root: Path, name: str) -> bytes:
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"source input must contain a regular {name}")
    return path.read_bytes()


def _read_source(source: Path | MinimalSetupRequest, name: str) -> bytes:
    if isinstance(source, MinimalSetupRequest):
        path = source.ore_file if name == "ore.xml" else source.files[name]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"source input must contain a regular {name}")
        return path.read_bytes()
    return _read(source, name)


def _required(node: ET.Element, path: str, expected: str | None = None) -> str:
    value = node.findtext(path)
    if value is None or not value.strip():
        raise ValueError(f"source configuration requires {path}")
    value = value.strip()
    if expected is not None and value != expected:
        raise ValueError(f"source configuration requires {path}={expected}")
    return value


def resolve_minimal_setup_eur_swaption_basket(
    source_input: str | Path | MinimalSetupRequest,
    discount_curve: DateDiscountCurve,
    projection_curve: DateDiscountCurve,
    *, model_context: MinimalSetupRunModelContext | None = None,
) -> MinimalSetupResolvedSwaptionBasket:
    """Resolve the configured constant-vol basket without embedding it in core."""
    request = source_input if isinstance(source_input, MinimalSetupRequest) else None
    root = request.input_root if request is not None else Path(source_input)
    if request is not None:
        request.validate_source_files()
    names = (
        "ore.xml", "simulation.xml", "todaysmarket.xml", "curveconfig.xml",
        "conventions.xml", "market_20160205_flat.txt",
    )
    if model_context is None:
        simulation_path = (request.files["simulation.xml"] if request is not None
                           else root / "simulation.xml")
        model_source = bind_source_file(simulation_path, "MinimalSetup simulation.xml")
        model_context = MinimalSetupRunModelContext(model_source)
    else:
        model_context.validate_source_input(source_input)
    contents = {
        name: (model_context.source.contents if name == "simulation.xml"
               else _read_source(request or root, name))
        for name in names
    }
    hashes = tuple((name, sha256(contents[name]).hexdigest()) for name in names)
    xml = {name: ET.fromstring(contents[name]) for name in names
           if name.endswith(".xml") and name != "simulation.xml"}

    asof_text = _required(xml["ore.xml"], "./Setup/Parameter[@name='asofDate']")
    asof = date.fromisoformat(asof_text)
    if request is None:
        _required(xml["ore.xml"], "./Markets/Parameter[@name='lgmcalibration']", "libor")
    elif request.resolved_market_roles["lgmcalibration"].selected_configuration != "default":
        raise ValueError("selected EUR calibration market role differs from the resolved source")

    cross_asset = model_context.model.cross_asset
    if cross_asset.domestic_currency != "EUR":
        raise ValueError("configured EUR LGM calibration model is missing")
    selected_models = [item for item in cross_asset.rate_models if item.currency == "EUR"]
    if len(selected_models) != 1 or selected_models[0].qualifier != "EUR":
        raise ValueError("configured EUR LGM calibration model is missing")
    model = selected_models[0]
    for path, expected in (("./CalibrationType", "Bootstrap"),
                           ("./Volatility/VolatilityType", "Hagan"),
                           ("./Reversion/ReversionType", "HullWhite")):
        if model.value(path.removeprefix("./")) != expected:
            raise ValueError(f"source configuration requires {path}={expected}")
    expiries = tuple(x.strip() for x in model.value(
        "CalibrationSwaptions/Expiries").split(","))
    terms = tuple(x.strip() for x in model.value(
        "CalibrationSwaptions/Terms").split(","))
    if not expiries or len(expiries) != len(terms) or any(not x for x in (*expiries, *terms)):
        raise ValueError("configured expiry and term baskets must be non-empty and aligned")
    if model.value("CalibrationSwaptions/Strikes", default="").strip():
        raise ValueError("only configured ATM calibration points are supported")

    market = xml["todaysmarket.xml"]
    if market.find("./Configuration[@id='libor']") is not None:
        raise ValueError("the explicit libor market configuration is unsupported")
    configuration = market.find("./Configuration[@id='default']")
    if configuration is None or {child.tag for child in configuration} != {
        "DiscountingCurvesId", "YieldCurvesId",
    }:
        raise ValueError("source default market configuration is missing or unsupported")
    _required(configuration, "./DiscountingCurvesId", "default")
    _required(configuration, "./YieldCurvesId", "default")
    discount_id = _required(market,
        "./DiscountingCurves[@id='default']/DiscountingCurve[@currency='EUR']",
        "Yield/EUR/EUR1D")
    projection_id = _required(market,
        "./IndexForwardingCurves[@id='default']/Index[@name='EUR-EURIBOR-6M']",
        "Yield/EUR/EUR6M")
    if request is not None:
        role = request.resolved_market_roles["lgmcalibration"]
        if (role.objects["DiscountingCurves"].values.get("EUR") != discount_id
                or role.objects["IndexForwardingCurves"].values.get("EUR-EURIBOR-6M")
                   != projection_id):
            raise ValueError("EUR swaption source references differ from the resolved calibration role")
    _required(market,
        "./SwaptionVolatilities[@id='default']/SwaptionVolatility[@currency='EUR']",
        "SwaptionVolatility/EUR/EUR_SWPTN")

    vol_node = xml["curveconfig.xml"].find(
        "./SwaptionVolatilities/SwaptionVolatility[CurveId='EUR_SWPTN']")
    if vol_node is None:
        raise ValueError("selected swaption volatility configuration is missing")
    for path, expected in (("./VolatilityType", "Lognormal"), ("./Dimension", "ATM"),
                           ("./Extrapolation", "Flat"),
                           ("./DayCounter", "Actual/365 (Fixed)"),
                           ("./Calendar", "TARGET"),
                           ("./BusinessDayConvention", "Following"),
                           ("./OptionTenors", "1Y"), ("./SwapTenors", "1Y"),
                           ("./ShortSwapIndexBase", "EUR-CMS-1Y"),
                           ("./SwapIndexBase", "EUR-CMS-30Y")):
        _required(vol_node, path, expected)

    for index_name in ("EUR-CMS-1Y", "EUR-CMS-30Y"):
        swap_index = xml["conventions.xml"].find(f"./SwapIndex[Id='{index_name}']")
        if swap_index is None:
            raise ValueError(f"selected swap index {index_name} is missing")
        _required(swap_index, "./Conventions", "EUR-6M-SWAP-CONVENTIONS")
        market_index = market.find(
            f"./SwapIndexCurves[@id='default']/SwapIndex[@name='{index_name}']")
        if market_index is None:
            raise ValueError(f"selected market swap index {index_name} is missing")
        _required(market_index, "./Discounting", "EUR-EONIA")
    _required(market,
        "./IndexForwardingCurves[@id='default']/Index[@name='EUR-EONIA']",
        "Yield/EUR/EUR1D")
    swap = xml["conventions.xml"].find("./Swap[Id='EUR-6M-SWAP-CONVENTIONS']")
    if swap is None:
        raise ValueError("selected six-month swap convention is missing")
    for field, value in (("FixedCalendar", "TARGET"), ("FixedFrequency", "Annual"),
                         ("FixedConvention", "MF"), ("FixedDayCounter", "A365"),
                         ("Index", "EUR-EURIBOR-6M")):
        _required(swap, f"./{field}", value)

    if discount_curve.reference_date != asof or projection_curve.reference_date != asof:
        raise ValueError("resolved curves must share the source asof date")
    # Validate the resolved curves before compiling any instruments.
    from ingot.calibration.lgm.swaption import source_curve_digest
    source_curve_digest(discount_curve)
    source_curve_digest(projection_curve)

    quote_id = "SWAPTION/RATE_LNVOL/EUR/1Y/1Y/ATM"
    matches = []
    for line in contents["market_20160205_flat.txt"].decode("utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if len(fields) == 3 and fields[1] == quote_id:
            try:
                matches.append((fields[0], float(fields[2])))
            except ValueError as exc:
                raise ValueError("selected swaption volatility quote is invalid") from exc
    if len(matches) != 1 or matches[0][0] != asof.strftime("%Y%m%d"):
        raise ValueError("one selected swaption quote on the source asof is required")
    volatility = matches[0][1]
    if not isfinite(volatility) or not 0 < volatility < 10:
        raise ValueError("selected lognormal volatility must be finite and positive")

    calendar = ql.TARGET()
    q_asof = ql.Date(asof.day, asof.month, asof.year)
    surface = ql.ConstantSwaptionVolatility(
        q_asof, calendar, ql.Following, volatility, ql.Actual365Fixed(),
        ql.ShiftedLognormal,
    )
    market_quotes = []
    conventions = []
    points = []
    for expiry_text, term_text in zip(expiries, terms, strict=True):
        expiry_period, term_period = ql.Period(expiry_text), ql.Period(term_text)
        expiry = calendar.advance(q_asof, expiry_period, ql.Following)
        start = calendar.advance(expiry, 2, ql.Days, ql.Following)
        end = calendar.advance(start, term_period, ql.ModifiedFollowing)
        vol = float(surface.volatility(expiry, term_period, 0.0))
        if not isfinite(vol) or vol <= 0:
            raise ValueError("resolved constant surface returned an invalid volatility")
        to_date = lambda value: date(value.year(), value.month(), value.dayOfMonth())
        selected_index = "EUR-CMS-1Y" if term_period <= ql.Period(1, ql.Years) else "EUR-CMS-30Y"
        quote = SwaptionQuote(
            f"{expiry_text}x{term_text}-ATM", to_date(expiry), to_date(start),
            to_date(end), None, 0.0, payer=True,
            provenance=f"{quote_id}:{expiry_text}x{term_text}:{dict(hashes)['market_20160205_flat.txt']}",
            volatility_reference_date=asof,
            volatility_day_counter="ACT/365F",
        )
        market_quotes.append(SwaptionMarketQuote(quote, "lognormal", vol))
        conventions.append(SwaptionConvention(
            profile=SwaptionModelProfile("EUR", "TARGET", selected_index,
                                         "EUR-EURIBOR-6M"),
            fixed_frequency="1Y", fixed_day_count="ACT/365F",
            model_day_count="ACT/365F", floating_frequency="6M",
            floating_day_count="ACT/360", coupon_projection="at_par",
        ))
        points.append((expiry_text, term_text, to_date(expiry), vol, 0.0, selected_index))

    basket = compile_swaption_market_basket(
        tuple(market_quotes), asof, discount_curve, tuple(conventions),
        projection_curve=projection_curve,
    )
    points = [(*point[:4], target.target_price, point[5])
              for point, target in zip(points, basket.targets, strict=True)]
    return MinimalSetupResolvedSwaptionBasket(
        basket, tuple(zip(expiries, terms, strict=True)), tuple(points), quote_id,
        volatility, hashes, discount_id, projection_id,
        "constant-lognormal-ATM-flat-extrapolation",
    )


__all__ = ["MinimalSetupResolvedSwaptionBasket",
           "resolve_minimal_setup_eur_swaption_basket"]
