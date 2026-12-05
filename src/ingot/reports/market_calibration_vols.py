"""Source-bound MinimalSetup FX and IR volatility calibration report rows."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

from ingot.market.minimal_setup import build_minimal_setup_actual_eur_basket
from ingot.market.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol
from ingot.calibration.minimal_setup.gbp import build_minimal_gbp_swaption_basket
from ingot.reports.schema import csv_report, name


CalibrationRowType = Literal["string", "bool"]


@dataclass(frozen=True, slots=True)
class VolatilityCalibrationObject:
    """Static metadata actually emitted by ORE for one configured surface.

    The source vol quote and independent pricing checks are retained as audit
    metadata, while only the fields emitted by the pinned writer are rendered.
    """

    market_object_type: Literal["fxVol", "irVol"]
    market_object_id: str
    source_quote_ids: tuple[str, ...]
    source_quote_values: tuple[float, ...]
    source_hashes: tuple[tuple[str, str], ...]
    fields: tuple[tuple[str, CalibrationRowType, str | bool], ...]

    def __post_init__(self) -> None:
        if self.market_object_type not in {"fxVol", "irVol"}:
            raise ValueError("unsupported volatility calibration object type")
        name(self.market_object_id, "market object ID")
        quote_ids, quote_values = tuple(self.source_quote_ids), tuple(self.source_quote_values)
        if not quote_ids or len(quote_ids) != len(quote_values) or len(set(quote_ids)) != len(quote_ids):
            raise ValueError("volatility calibration needs unique computed source quotes")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
               not 0.0 < float(value) < 10.0 for value in quote_values):
            raise ValueError("source volatility quotes must be positive and finite")
        hashes = tuple(self.source_hashes)
        if not hashes or any(not name(key, "source file") or len(digest) != 64 for key, digest in hashes):
            raise ValueError("source-bound volatility calibration hashes are incomplete")
        fields = tuple(self.fields)
        seen = set()
        for key, kind, value in fields:
            name(key, "calibration result ID")
            if key in seen or kind not in {"string", "bool"}:
                raise ValueError("duplicate or unsupported volatility report field")
            if kind == "string" and (not isinstance(value, str) or not value):
                raise ValueError("volatility report string must be nonempty")
            if kind == "bool" and type(value) is not bool:
                raise ValueError("volatility report boolean is invalid")
            seen.add(key)
        expected = ("dayCounter", "calendar", "atmType", "deltaType",
                    "longTermAtmType", "longTermDeltaType", "switchTenor",
                    "riskReversalInFavorOf", "butterflyStyle", "isArbitrageFree")
        expected_ir = ("dayCounter", "calendar", "isArbitrageFree", "volatilityType")
        if tuple(key for key, _, _ in fields) != (expected if self.market_object_type == "fxVol" else expected_ir):
            raise ValueError("volatility metadata does not match native static row manifest")
        object.__setattr__(self, "source_quote_ids", quote_ids)
        object.__setattr__(self, "source_quote_values", tuple(float(v) for v in quote_values))
        object.__setattr__(self, "source_hashes", hashes)
        object.__setattr__(self, "fields", fields)


def _curve_config(root: Path) -> tuple[ET.Element, bytes]:
    path = root / "curveconfig.xml"
    if path.is_symlink() or not path.is_file():
        raise ValueError("raw MinimalSetup curveconfig.xml is required")
    data = path.read_bytes()
    node = ET.fromstring(data)
    if node.tag != "CurveConfiguration":
        raise ValueError("MinimalSetup curveconfig.xml root is invalid")
    if node.find(".//Report") is not None:
        raise ValueError("configured volatility report grids require a separate row serializer")
    return node, data


def build_minimal_setup_volatility_calibration_objects(
    engine_input: str | Path, gbp_input: str | Path,
) -> tuple[VolatilityCalibrationObject, ...]:
    """Build ORE's static vol report rows from raw inputs and computed targets."""
    engine, gbp = Path(engine_input), Path(gbp_input)
    config, config_bytes = _curve_config(engine)
    if config_bytes != (gbp / "curveconfig.xml").read_bytes():
        raise ValueError("EUR and GBP raw volatility configurations differ")

    fx_node = config.find("./FXVolatilities/FXVolatility[CurveId='EURGBP']")
    if fx_node is None or (fx_node.findtext("./Dimension") or "").strip() != "ATM":
        raise ValueError("MinimalSetup EURGBP ATM volatility config is required")
    if fx_node.findtext("./Calendar") or fx_node.findtext("./DayCounter"):
        raise ValueError("MinimalSetup FX report default requires absent Calendar and DayCounter")
    if fx_node.findtext("./ConventionsID") or fx_node.findtext("./Conventions"):
        raise ValueError("MinimalSetup FX report default conventions require a separate serializer")

    fx = build_minimal_setup_eurgbp_fx_vol(engine, gbp)
    eur = build_minimal_setup_actual_eur_basket(engine, through_date=date(2040, 2, 5))
    gbp_basket = build_minimal_gbp_swaption_basket(gbp)
    if len(fx.targets) != 6 or len(eur.basket.instruments) != 11 or len(gbp_basket.targets) != 11:
        raise ValueError("MinimalSetup volatility source targets are incomplete")
    if abs(fx.source_quote_residual) > 1e-15 or any(
            abs(target.target_eur_per_gbp - target.independent_eur_per_gbp) > 1e-12
            for target in fx.targets):
        raise ValueError("FX source volatility did not pass its computed repricing checks")
    if (eur.basket.observation.source_volatility_type != "Lognormal" or
            len(eur.basket.evaluated_points) != 11 or
            any(abs(inst.target_price - point[4]) > 1e-12
                for inst, point in zip(eur.basket.instruments, eur.basket.evaluated_points))):
        raise ValueError("EUR swaption volatility did not pass source repricing checks")
    if (gbp_basket.surface != "QuantLib ConstantSwaptionVolatility normal ATM" or
            len(gbp_basket.targets) != 11 or
            any(abs(target.price - target.independent_price) > 1e-12 for target in gbp_basket.targets)):
        raise ValueError("GBP swaption volatility did not pass source repricing checks")

    source_hashes = fx.source_hashes
    fx_object = VolatilityCalibrationObject(
        "fxVol", "EURGBP", (fx.source_quote_id,), (fx.source_quote_vol,), source_hashes,
        (("dayCounter", "string", "na"), ("calendar", "string", "na"),
         ("atmType", "string", "AtmDeltaNeutral"), ("deltaType", "string", "Spot"),
         ("longTermAtmType", "string", "AtmDeltaNeutral"),
         ("longTermDeltaType", "string", "Fwd"), ("switchTenor", "string", "2Y"),
         ("riskReversalInFavorOf", "string", "Call"), ("butterflyStyle", "string", "Broker"),
         ("isArbitrageFree", "bool", True)),
    )

    result = [fx_object]
    for object_id, surface_node, quote_id, quote, volatility_type in (
        ("SwaptionVolatility/EUR/EUR_SWPTN",
         config.find("./SwaptionVolatilities/SwaptionVolatility[CurveId='EUR_SWPTN']"),
         eur.basket.observation.instrument.quote.quote_id,
         eur.basket.observation.source_volatility, "ShiftedLognormal"),
        ("SwaptionVolatility/GBP/GBP_SWPTN",
         config.find("./SwaptionVolatilities/SwaptionVolatility[CurveId='GBP_SWPTN']"),
         gbp_basket.observation_id, gbp_basket.observation, "Normal"),
    ):
        if surface_node is None:
            raise ValueError(f"missing MinimalSetup surface config {object_id}")
        day_counter = (surface_node.findtext("./DayCounter") or "").strip()
        calendar_code = (surface_node.findtext("./Calendar") or "").strip()
        if day_counter != "Actual/365 (Fixed)" or calendar_code not in {"TARGET", "UK"}:
            raise ValueError(f"unsupported MinimalSetup swaption convention {object_id}")
        calendar = "TARGET" if calendar_code == "TARGET" else "UK settlement"
        hashes = tuple(eur.basket.observation.source_hashes) if "EUR" in object_id else gbp_basket.source_hashes
        result.append(VolatilityCalibrationObject(
            "irVol", object_id, (quote_id,), (quote,), hashes,
            (("dayCounter", "string", "Actual/365 (Fixed)"),
             ("calendar", "string", calendar), ("isArbitrageFree", "bool", True),
             ("volatilityType", "string", volatility_type)),
        ))
    return tuple(result)


def render_volatility_calibration_rows(
    objects: tuple[VolatilityCalibrationObject, ...], *,
    required_fx_ids: tuple[str, ...] = ("EURGBP",),
    required_ir_ids: tuple[str, ...] = (
        "SwaptionVolatility/EUR/EUR_SWPTN", "SwaptionVolatility/GBP/GBP_SWPTN"),
) -> str:
    """Render native static rows in ORE FX-then-IR object map order."""
    objects = tuple(objects)
    if (any(not isinstance(obj, VolatilityCalibrationObject) for obj in objects)
            or {o.market_object_id for o in objects if o.market_object_type == "fxVol"} != set(required_fx_ids)
            or {o.market_object_id for o in objects if o.market_object_type == "irVol"} != set(required_ir_ids)
            or len({o.market_object_id for o in objects}) != len(objects)):
        raise ValueError("complete computed FX and IR volatility manifest is required")
    ordered = sorted((o for o in objects if o.market_object_type == "fxVol"),
                     key=lambda o: o.market_object_id)
    ordered += sorted((o for o in objects if o.market_object_type == "irVol"),
                      key=lambda o: o.market_object_id)
    rows = []
    for obj in ordered:
        for result_id, kind, value in obj.fields:
            rendered = ("true" if value else "false") if kind == "bool" else str(value)
            rows.append((obj.market_object_type, obj.market_object_id, result_id,
                         "", "", "", kind, rendered))
    return csv_report(("MarketObjectType", "MarketObjectId", "ResultId", "ResultKey1",
                       "ResultKey2", "ResultKey3", "ResultType", "ResultValue"), rows)
