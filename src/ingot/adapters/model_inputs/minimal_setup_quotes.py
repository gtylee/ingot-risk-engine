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
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.source_binding import bind_source_file
from ingot.market_types import ResolvedMarketRole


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


def _role_reference(role: ResolvedMarketRole, section: str, key: str, object_type: str,
                    currency: str) -> str:
    mapping = role.objects.get(section)
    reference = None if mapping is None else mapping.values.get(key)
    if not isinstance(reference, str):
        raise ValueError(
            f"selected {role.role} market role requires {object_type}/{currency}/<id> for {key}")
    parts = tuple(reference.split("/"))
    if (len(parts) != 3 or parts[0] != object_type or parts[1] != currency
            or not parts[2]):
        raise ValueError(
            f"selected {role.role} market role requires {object_type}/{currency}/<id> for {key}")
    return reference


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
        market_path = root / "todaysmarket.xml"
        role = resolve_market_roles(xml["ore.xml"], market_path).get("lgmcalibration")
    else:
        role = request.resolved_market_roles.get("lgmcalibration")
    if (role is None or role.selected_configuration != "default"
            or (request is None and role.requested_configuration != "libor")):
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
    configurations = [node for node in market.findall("./Configuration")
                      if node.get("id", "default") == role.selected_configuration]
    configuration = configurations[0] if len(configurations) == 1 else None
    configuration_values = ({child.tag: (child.text or "").strip()
                             for child in configuration}
                            if configuration is not None else {})
    discounting_role = role.objects["DiscountingCurves"]
    yield_role = role.objects["YieldCurves"]
    if (configuration is None
            or set(configuration_values) != {"DiscountingCurvesId", "YieldCurvesId"}
            or configuration_values["DiscountingCurvesId"] != discounting_role.selected_id
            or configuration_values["YieldCurvesId"] != yield_role.selected_id):
        raise ValueError("source default market configuration is missing or unsupported")
    discount_id = _role_reference(role, "DiscountingCurves", "EUR", "Yield", "EUR")
    projection_id = _role_reference(
        role, "IndexForwardingCurves", "EUR-EURIBOR-6M", "Yield", "EUR")
    eonia_id = _role_reference(
        role, "IndexForwardingCurves", "EUR-EONIA", "Yield", "EUR")
    volatility_reference = _role_reference(
        role, "SwaptionVolatilities", "EUR", "SwaptionVolatility", "EUR")
    volatility_curve_id = volatility_reference.split("/")[2]

    volatility_nodes = xml["curveconfig.xml"].findall(
        "./SwaptionVolatilities/SwaptionVolatility")
    matching_volatility_nodes = [node for node in volatility_nodes
                                 if (node.findtext("./CurveId") or "").strip()
                                 == volatility_curve_id]
    vol_node = matching_volatility_nodes[0] if len(matching_volatility_nodes) == 1 else None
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
    if not eonia_id:
        raise ValueError("selected EUR calibration market role omits the EUR overnight curve")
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
