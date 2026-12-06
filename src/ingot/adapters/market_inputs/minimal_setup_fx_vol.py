"""Pinned raw MinimalSetup FX quote adapter over the generic Black kernel."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.direct_zero import build_selected_direct_zero_curve
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.errors import UnsupportedInputError
from ingot.market.minimal_setup_fx_vol import MinimalFxTarget, MinimalFxVolClosure
from ingot.products.fx_black import FxBlackExpiry, FxBlackTargetSpec, build_fx_black_targets


_PINNED_COMMON = {
    "curveconfig.xml": "3570f2ab573292cc58311ba88c9f0c50972c6925614217984ec79fe659a01022",
    "conventions.xml": "0df963e4eb840944a7a1c4e8a48f11840cf56f52cccf111863cb7fef3c881f62",
    "todaysmarket.xml": "782a7b6a9bc7ee6ef9fe2bdf586a84ba9824f84d54634d379056749e811d44d3",
    "market_20160205_flat.txt": "8fcf97652cf938b692a777c05525d8664d46ab6cb1a973ececce4dfd5d66b85a",
}
_SIMULATION_SHA = "da10df8fa5f86244f66a327039f04db61d67e9bea7a9281869a9e48cff13e03c"
_PRICING_SHA = "f9b9a6e13cd853c38dc2badf83af764134eee8ed8c791ca4daa3c5e77c5a64ba"
_PYTHONORE_ORE_SHA = "6c70f82ec28c02051b352f4c63b859e8fa15c4341b41347802f9fae74f4f0f98"
_ENGINE_ORE_SHA = "5e40e2e3ba2e130bede875567ca9ad906c61fd7af26d4eed1cf71cb145d8079a"


def _read(path: Path, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError(f"{label} must be a regular source file")
    return path.read_bytes()


def _one(root: ET.Element, path: str, label: str) -> ET.Element:
    found = root.findall(path)
    if len(found) != 1:
        raise UnsupportedInputError(f"exactly one {label} is required")
    return found[0]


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


def build_minimal_setup_eurgbp_fx_vol(source_input: Path,
                                      gbp_pin_input: Path) -> MinimalFxVolClosure:
    """Resolve raw EURGBP ATM inputs and price source targets with generic Black."""
    source, gbp_source = Path(source_input), Path(gbp_pin_input)
    source_files = {name: _read(source / name, name) for name in (
        "ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
        "market_20160205_flat.txt", "simulation.xml", "pricingengine.xml")}
    gbp_files = {name: _read(gbp_source / name, f"GBP {name}") for name in (
        "ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
        "market_20160205_flat.txt")}
    for name, expected in _PINNED_COMMON.items():
        if sha256(source_files[name]).hexdigest() != expected or sha256(gbp_files[name]).hexdigest() != expected:
            raise UnsupportedInputError(f"{name} differs from pinned MinimalSetup source")
    if sha256(source_files["simulation.xml"]).hexdigest() != _SIMULATION_SHA:
        raise UnsupportedInputError("simulation.xml differs from pinned MinimalSetup")
    if sha256(source_files["pricingengine.xml"]).hexdigest() != _PRICING_SHA:
        raise UnsupportedInputError("pricingengine.xml differs from pinned MinimalSetup")
    if sha256(source_files["ore.xml"]).hexdigest() != _ENGINE_ORE_SHA:
        raise UnsupportedInputError("Engine ore.xml differs from pinned MinimalSetup")
    if sha256(gbp_files["ore.xml"]).hexdigest() != _PYTHONORE_ORE_SHA:
        raise UnsupportedInputError("PythonORE ore.xml differs from pinned MinimalSetup")
    for name in ("todaysmarket.xml", "curveconfig.xml", "conventions.xml", "market_20160205_flat.txt"):
        if source_files[name] != gbp_files[name]:
            raise UnsupportedInputError("EUR and GBP raw market source identities differ")

    ore = ET.fromstring(source_files["ore.xml"])
    pythonore_ore = ET.fromstring(gbp_files["ore.xml"])
    asof_text = (_one(ore, "./Setup/Parameter[@name='asofDate']", "asof date").text or "").strip()
    if asof_text != "2016-02-05":
        raise UnsupportedInputError("MinimalSetup asof differs from pinned source")
    asof = date.fromisoformat(asof_text)
    _value(ore, "./Markets/Parameter[@name='fxcalibration']", "libor", "FX calibration selector")
    _value(pythonore_ore, "./Markets/Parameter[@name='pricing']", "default", "PythonORE pricing selector")
    market_path = source / "todaysmarket.xml"
    role = _market_role(source_files["ore.xml"], market_path)
    gbp_role = _market_role(gbp_files["ore.xml"], gbp_source / "todaysmarket.xml")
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

    eur_curve = build_selected_direct_zero_curve(asof=asof, market_role=role,
        object_section="DiscountingCurves", market_key="EUR",
        curve_config_file=source / "curveconfig.xml", conventions_file=source / "conventions.xml",
        market_file=source / "market_20160205_flat.txt")
    gbp1d = build_selected_direct_zero_curve(asof=asof, market_role=gbp_role,
        object_section="DiscountingCurves", market_key="GBP",
        curve_config_file=gbp_source / "curveconfig.xml", conventions_file=gbp_source / "conventions.xml",
        market_file=gbp_source / "market_20160205_flat.txt")
    gbp6m = build_selected_direct_zero_curve(asof=asof, market_role=gbp_role,
        object_section="IndexForwardingCurves", market_key="GBP-LIBOR-6M",
        curve_config_file=gbp_source / "curveconfig.xml", conventions_file=gbp_source / "conventions.xml",
        market_file=gbp_source / "market_20160205_flat.txt")
    for selected, raw_files in ((eur_curve, source_files), (gbp1d, gbp_files), (gbp6m, gbp_files)):
        expected_sources = {
            "curveconfig.xml": sha256(raw_files["curveconfig.xml"]).hexdigest(),
            "conventions.xml": sha256(raw_files["conventions.xml"]).hexdigest(),
            "market_20160205_flat.txt": sha256(raw_files["market_20160205_flat.txt"]).hexdigest(),
        }
        if dict(selected.source_sha256) != expected_sources:
            raise UnsupportedInputError("direct-zero input changed after FX source validation")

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

    simulation = ET.fromstring(source_files["simulation.xml"])
    foreign, domestic = source_foreign, source_domestic
    model = _one(simulation,
        f".//ForeignExchangeModels/CrossCcyLGM[@foreignCcy='{foreign}']", "FX calibration model")
    _value(model, "./DomesticCcy", domestic, "FX domestic currency")
    _value(model, "./CalibrationType", "Bootstrap", "FX calibration type")
    _value(model, "./Sigma/Calibrate", "Y", "FX sigma calibration flag")
    _value(model, "./Sigma/ParamType", "Piecewise", "FX sigma parameter type")
    tenor_text = (_one(model, "./CalibrationOptions/Expiries", "FX target expiries").text or "").strip()
    tenors = tuple(part.strip() for part in tenor_text.split(",") if part.strip())
    strikes = (_one(model, "./CalibrationOptions/Strikes", "FX target strikes").text or "").strip()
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
        calendar, ql.Actual365Fixed(), expiries, eur_curve.result.curve,
        gbp1d.result.curve, use_domestic_time_for_foreign_curve=True))
    targets = tuple(MinimalFxTarget(
        item.expiry_label, item.expiry, item.spot_domestic_per_foreign,
        item.date_forward, item.helper_forward, item.strike, item.volatility,
        item.domestic_time, item.target_price, item.independent_price, item.price_residual)
        for item in target_set.targets)
    hashes = tuple(sorted((name, sha256(data).hexdigest())
                          for name, data in source_files.items())) + (
        ("gbp_pin_ore.xml", sha256(gbp_files["ore.xml"]).hexdigest()),)
    return MinimalFxVolClosure(
        asof, f"{source_domestic}{source_foreign}", f"{foreign}{domestic}", quote_id,
        quote_vol, quote_expiry, target_set.quote_residual, targets, hashes,
        target_set.volatility_curve, role)


__all__ = ["build_minimal_setup_eurgbp_fx_vol"]
