"""Pinned raw MinimalSetup FX quote adapter over the generic Black kernel."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.model_inputs.minimal_setup import MinimalSetupRunModelContext
from ingot.adapters.market_inputs.direct_zero import build_selected_direct_zero_curve
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.minimal_setup_market import MinimalSetupRunMarketContext
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.errors import UnsupportedInputError
from ingot.market.minimal_setup_fx_vol import MinimalFxTarget, MinimalFxVolClosure
from ingot.products.fx_black import FxBlackExpiry, FxBlackTargetSpec, build_fx_black_targets


def _read(path: Path, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError(f"{label} must be a regular source file")
    return path.read_bytes()


def _one(root: ET.Element, path: str, label: str) -> ET.Element:
    found = root.findall(path)
    if len(found) != 1:
        raise UnsupportedInputError(f"exactly one {label} is required")
    return found[0]


def _semantic_xml(data: bytes):
    """Return ordered XML content with indentation and comments omitted."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise UnsupportedInputError("invalid MinimalSetup market XML") from exc

    def visit(node):
        return (node.tag, tuple(sorted(node.attrib.items())),
                (node.text or "").strip(), tuple(visit(child) for child in node))

    return visit(root)


def _semantic_market(data: bytes):
    rows = []
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise UnsupportedInputError("MinimalSetup market data must be UTF-8") from exc
    for number, line in enumerate(lines, start=1):
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if len(fields) != 3:
            raise UnsupportedInputError(f"invalid MinimalSetup market row on line {number}")
        try:
            value = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid MinimalSetup market value on line {number}") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"nonfinite MinimalSetup market value on line {number}")
        rows.append((fields[0], fields[1], value.hex()))
    return tuple(sorted(rows))


def _value(root: ET.Element, path: str, expected: str, label: str) -> None:
    if (_one(root, path, label).text or "").strip() != expected:
        raise UnsupportedInputError(f"{label} differs from pinned MinimalSetup source")


def _market_quote(data: bytes, asof: date, quote_id: str) -> float:
    values = []
    for line in data.decode("utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if not fields or len(fields) != 3 or fields[1] != quote_id:
            continue
        if fields[0] != asof.strftime("%Y%m%d"):
            raise UnsupportedInputError(f"FX quote {quote_id!r} has the wrong asof")
        try:
            value = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid FX quote {quote_id!r}") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"nonfinite FX quote {quote_id!r}")
        values.append(value)
    if len(values) != 1:
        raise UnsupportedInputError(f"one selected FX quote {quote_id!r} is required")
    return values[0]


def _market_role(ore_bytes: bytes, market_path: Path):
    try:
        root = ET.fromstring(ore_bytes)
        return resolve_market_roles(root, market_path)["pricing"]
    except Exception as exc:
        if isinstance(exc, UnsupportedInputError):
            raise
        raise UnsupportedInputError(f"cannot resolve MinimalSetup FX market role: {exc}") from exc


def _calendar(currency: str) -> ql.Calendar:
    if currency == "EUR":
        return ql.TARGET()
    if currency == "GBP":
        return ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    raise UnsupportedInputError(f"no source FX calendar is configured for {currency!r}")


def _tenor(text: str) -> ql.Period:
    match = re.fullmatch(r"([1-9][0-9]*)([DWMY])", text.strip())
    if match is None:
        raise UnsupportedInputError(f"unsupported source FX tenor {text!r}")
    return ql.Period(int(match[1]), {"D": ql.Days, "W": ql.Weeks,
                                    "M": ql.Months, "Y": ql.Years}[match[2]])


def build_minimal_setup_eurgbp_fx_vol(
    source_input: Path | MinimalSetupRequest,
    gbp_pin_input: Path | None = None,
    *, market_context: MinimalSetupRunMarketContext | None = None,
    model_context: MinimalSetupRunModelContext | None = None,
) -> MinimalFxVolClosure:
    """Resolve raw EURGBP ATM inputs and price source targets with generic Black."""
    request = source_input if isinstance(source_input, MinimalSetupRequest) else None
    if request is not None:
        if gbp_pin_input is not None:
            raise ValueError("a resolved MinimalSetup request is one FX market source")
        request.validate_source_files()
        source = gbp_source = request.input_root
        source_names = (
            "ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
            "market_20160205_flat.txt", "simulation.xml", "pricingengine.xml")
        source_files = {name: (request.ore_file if name == "ore.xml"
                               else request.files[name]).read_bytes()
                        for name in source_names}
        gbp_files = {name: source_files[name] for name in (
            "ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
            "market_20160205_flat.txt")}
    else:
        if gbp_pin_input is None:
            raise ValueError("both raw source roots are required for the two-source FX route")
        source, gbp_source = Path(source_input), Path(gbp_pin_input)
        source_files = {name: _read(source / name, name) for name in (
            "ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
            "market_20160205_flat.txt", "simulation.xml", "pricingengine.xml")}
        gbp_files = {name: _read(gbp_source / name, f"GBP {name}") for name in (
            "ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
            "market_20160205_flat.txt")}
    role_market = None
    if market_context is not None:
        if request is None:
            raise ValueError("run-scoped MinimalSetup market context requires its resolved request")
        market_context.validate(request)
        role_market = market_context.role("fxcalibration")
    if request is None:
        for name in ("todaysmarket.xml", "curveconfig.xml", "conventions.xml"):
            if _semantic_xml(source_files[name]) != _semantic_xml(gbp_files[name]):
                raise UnsupportedInputError("EUR and GBP market XML semantics differ")
        if _semantic_market(source_files["market_20160205_flat.txt"]
                            ) != _semantic_market(gbp_files["market_20160205_flat.txt"]):
            raise UnsupportedInputError("EUR and GBP market quote values differ")

    ore = ET.fromstring(source_files["ore.xml"])
    pythonore_ore = ET.fromstring(gbp_files["ore.xml"])
    asof_text = (_one(ore, "./Setup/Parameter[@name='asofDate']", "asof date").text or "").strip()
    if asof_text != "2016-02-05":
        raise UnsupportedInputError("MinimalSetup asof differs from pinned source")
    asof = date.fromisoformat(asof_text)
    market_path = source / "todaysmarket.xml"
    if request is None:
        role = _market_role(source_files["ore.xml"], market_path)
        gbp_role = _market_role(gbp_files["ore.xml"], gbp_source / "todaysmarket.xml")
    else:
        role = (role_market.eur.snapshot.selected_market_role if role_market is not None
                else request.resolved_market_roles["fxcalibration"])
        gbp_role = role
    vol_reference = role.objects["FxVolatilities"].values.get("EURGBP")
    if vol_reference != "FXVolatility/EUR/GBP/EURGBP":
        raise UnsupportedInputError("EURGBP volatility role differs from source")
    spot_reference = role.objects["FxSpots"].values.get("EURGBP")
    if spot_reference != "FX/EUR/GBP":
        raise UnsupportedInputError("EURGBP spot role differs from source")
    if (gbp_role.objects["DiscountingCurves"].values.get("GBP") != "Yield/GBP/GBP1D"
            or role.objects["DiscountingCurves"].values.get("EUR") != "Yield/EUR/EUR1D"
            or gbp_role.objects["IndexForwardingCurves"].values.get("GBP-LIBOR-6M") != "Yield/GBP/GBP6M"):
        raise UnsupportedInputError("selected EUR/GBP curve roles differ from MinimalSetup")

    if role_market is not None:
        role_snapshot = role_market.eur.snapshot
        if (role_snapshot.currency_discount_curves["EUR"] != "EUR1D"
                or role_snapshot.currency_discount_curves["GBP"] != "GBP1D"
                or role_snapshot.index_forward_curves["GBP-LIBOR-6M"] != "GBP6M"):
            raise UnsupportedInputError("resolved FX market context has unsupported curve roles")
        quote_residuals = dict(role_market.eur.quote_residuals)
        for curve_id in ("EUR1D", "GBP1D", "GBP6M"):
            for quote_id, _ in role_snapshot.curve_quotes[curve_id]:
                if abs(quote_residuals.get(quote_id, float("inf"))) > 1e-10:
                    raise UnsupportedInputError(
                        f"source FX curve quote {quote_id} lacks independent repricing")
        eur_curve_q = role_market.eur.market.discount_curves["EUR"]
        gbp1d_q = role_market.eur.market.discount_curves["GBP"]
    else:
        eur_curve = build_selected_direct_zero_curve(asof=asof, market_role=role,
            object_section="DiscountingCurves", market_key="EUR",
            curve_config_file=(request.files["curveconfig.xml"] if request else source / "curveconfig.xml"),
            conventions_file=(request.files["conventions.xml"] if request else source / "conventions.xml"),
            market_file=(request.files["market_20160205_flat.txt"] if request else source / "market_20160205_flat.txt"))
        gbp1d = build_selected_direct_zero_curve(asof=asof, market_role=gbp_role,
            object_section="DiscountingCurves", market_key="GBP",
            curve_config_file=(request.files["curveconfig.xml"] if request else gbp_source / "curveconfig.xml"),
            conventions_file=(request.files["conventions.xml"] if request else gbp_source / "conventions.xml"),
            market_file=(request.files["market_20160205_flat.txt"] if request else gbp_source / "market_20160205_flat.txt"))
        gbp6m = build_selected_direct_zero_curve(asof=asof, market_role=gbp_role,
            object_section="IndexForwardingCurves", market_key="GBP-LIBOR-6M",
            curve_config_file=(request.files["curveconfig.xml"] if request else gbp_source / "curveconfig.xml"),
            conventions_file=(request.files["conventions.xml"] if request else gbp_source / "conventions.xml"),
            market_file=(request.files["market_20160205_flat.txt"] if request else gbp_source / "market_20160205_flat.txt"))
        market_data_source_name = (request.files["market_20160205_flat.txt"].name
                                   if request is not None else "market_20160205_flat.txt")
        for selected, raw_files in ((eur_curve, source_files), (gbp1d, gbp_files), (gbp6m, gbp_files)):
            expected_sources = {
                "curveconfig.xml": sha256(raw_files["curveconfig.xml"]).hexdigest(),
                "conventions.xml": sha256(raw_files["conventions.xml"]).hexdigest(),
                market_data_source_name:
                    sha256(raw_files["market_20160205_flat.txt"]).hexdigest(),
            }
            if dict(selected.source_sha256) != expected_sources:
                raise UnsupportedInputError("direct-zero input changed after FX source validation")
        eur_curve_q, gbp1d_q = eur_curve.result.curve, gbp1d.result.curve

    config = ET.fromstring(source_files["curveconfig.xml"])
    vol_node = _one(config, "./FXVolatilities/FXVolatility[CurveId='EURGBP']", "EURGBP volatility curve")
    if {child.tag for child in vol_node} != {"CurveId", "CurveDescription", "Dimension", "Expiries", "FXSpotID"}:
        raise UnsupportedInputError("unsupported EURGBP volatility configuration fields")
    pair_match = re.fullmatch(r"FX/([A-Z]{3})/([A-Z]{3})", spot_reference)
    if pair_match is None:
        raise UnsupportedInputError("unsupported selected FX spot reference")
    source_domestic, source_foreign = pair_match.groups()
    quote_tenor = (vol_node.findtext("./Expiries") or "").strip()
    dimension = (vol_node.findtext("./Dimension") or "").strip()
    if dimension != "ATM" or not quote_tenor:
        raise UnsupportedInputError("only one explicit ATM source FX quote is supported")
    quote_id = f"FX_OPTION/RATE_LNVOL/{source_domestic}/{source_foreign}/{quote_tenor}/{dimension}"
    quote_vol = _market_quote(source_files["market_20160205_flat.txt"], asof, quote_id)
    if quote_vol <= 0:
        raise UnsupportedInputError("FX ATM quote must be positive")
    spot_id = f"FX/RATE/{source_domestic}/{source_foreign}"
    source_spot = _market_quote(source_files["market_20160205_flat.txt"], asof, spot_id)
    if source_spot <= 0:
        raise UnsupportedInputError("FX spot quote must be positive")
    _value(vol_node, "./FXSpotID", spot_reference, "FX volatility spot reference")

    simulation_sha256 = sha256(source_files["simulation.xml"]).hexdigest()
    if model_context is None:
        simulation_model = parse_ore_simulation_model(source_files["simulation.xml"])
    else:
        if model_context.source_simulation_sha256 != simulation_sha256:
            raise UnsupportedInputError(
                "FX target source differs from the resolved simulation model context")
        simulation_model = model_context.model
    foreign, domestic = source_foreign, source_domestic
    matches = tuple(item for item in simulation_model.cross_asset.fx_models
                    if item.foreign_currency == foreign)
    if len(matches) != 1:
        raise UnsupportedInputError("one selected source FX calibration model is required")
    model = matches[0]

    def model_value(path: str, label: str, expected: str | None = None) -> str:
        try:
            value = model.value(path)
        except ValueError as exc:
            raise UnsupportedInputError(f"source FX model is missing {label}") from exc
        if expected is not None and value != expected:
            raise UnsupportedInputError(f"{label} differs from pinned MinimalSetup source")
        return value

    if model.domestic_currency != domestic:
        raise UnsupportedInputError("FX domestic currency differs from selected FX spot")
    model_value("CalibrationType", "FX calibration type", "Bootstrap")
    model_value("Sigma/Calibrate", "FX sigma calibration flag", "Y")
    model_value("Sigma/ParamType", "FX sigma parameter type", "Piecewise")
    tenor_text = model_value("CalibrationOptions/Expiries", "FX target expiries").strip()
    tenors = tuple(part.strip() for part in tenor_text.split(",") if part.strip())
    strikes = model_value("CalibrationOptions/Strikes", "FX target strikes",
                          expected="")
    if not tenors or strikes:
        raise UnsupportedInputError("source FX targets must have explicit expiries and ATMF strikes")
    pricing = ET.fromstring(source_files["pricingengine.xml"])
    fx_engine = _one(pricing, "./Product[@type='FxOption']", "FX option pricing engine")
    _value(fx_engine, "./Model", "GarmanKohlhagen", "FX option model")
    _value(fx_engine, "./Engine", "AnalyticEuropeanEngine", "FX option engine")

    calendar = ql.JointCalendar(_calendar(domestic), _calendar(foreign))
    asof_q = ql.Date.from_date(asof)
    quote_expiry_q = calendar.advance(asof_q, _tenor(quote_tenor))
    quote_expiry = date(quote_expiry_q.year(), quote_expiry_q.month(), quote_expiry_q.dayOfMonth())
    expiries = tuple(FxBlackExpiry(text, date((expiry := asof_q + _tenor(text)).year(),
                                                expiry.month(), expiry.dayOfMonth()))
                     for text in tenors)
    target_set = build_fx_black_targets(FxBlackTargetSpec(
        asof, foreign, domestic, 1.0 / source_spot, quote_vol, quote_expiry,
        calendar, ql.Actual365Fixed(), expiries, eur_curve_q,
        gbp1d_q, use_domestic_time_for_foreign_curve=True))
    targets = tuple(MinimalFxTarget(
        item.expiry_label, item.expiry, item.spot_domestic_per_foreign,
        item.date_forward, item.helper_forward, item.strike, item.volatility,
        item.domestic_time, item.target_price, item.independent_price, item.price_residual)
        for item in target_set.targets)
    hashes = tuple(sorted((name, sha256(data).hexdigest())
                          for name, data in source_files.items()))
    if request is None:
        hashes += tuple(sorted((f"gbp_pin_{name}", sha256(data).hexdigest())
                               for name, data in gbp_files.items()))
    return MinimalFxVolClosure(
        asof, f"{source_domestic}{source_foreign}", f"{foreign}{domestic}", quote_id,
        quote_vol, quote_expiry, target_set.quote_residual, targets, hashes,
        target_set.volatility_curve, role)


__all__ = ["build_minimal_setup_eurgbp_fx_vol"]
