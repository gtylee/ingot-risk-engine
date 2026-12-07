"""Source-bound MinimalSetup FX and IR volatility calibration report rows."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
from ingot.adapters.market_inputs.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol
from ingot.adapters.model_inputs.minimal_setup_gbp import build_minimal_gbp_swaption_basket
from ingot.adapters.minimal_setup_market import MinimalSetupRunMarketContext
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.reports.market_calibration_vols import VolatilityCalibrationObject


def _curve_config(root: Path | MinimalSetupRequest) -> tuple[ET.Element, bytes]:
    path = (root.files["curveconfig.xml"] if isinstance(root, MinimalSetupRequest)
            else root / "curveconfig.xml")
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
    engine_input: str | Path | MinimalSetupRequest,
    gbp_input: str | Path | None = None,
    *, market_context: MinimalSetupRunMarketContext | None = None,
) -> tuple[VolatilityCalibrationObject, ...]:
    """Build ORE's static vol report rows from raw inputs and computed targets."""
    request = engine_input if isinstance(engine_input, MinimalSetupRequest) else None
    if request is not None:
        if gbp_input is not None:
            raise ValueError("a resolved request is the complete calibration source contract")
        request.validate_source_files()
        engine = gbp = request
    else:
        if gbp_input is None:
            raise ValueError("EUR and GBP raw source roots are required")
        engine, gbp = Path(engine_input), Path(gbp_input)
    config, config_bytes = _curve_config(engine)
    gbp_config_bytes = (_curve_config(gbp)[1] if isinstance(gbp, MinimalSetupRequest)
                        else (gbp / "curveconfig.xml").read_bytes())
    if config_bytes != gbp_config_bytes:
        raise ValueError("EUR and GBP raw volatility configurations differ")

    fx_node = config.find("./FXVolatilities/FXVolatility[CurveId='EURGBP']")
    if fx_node is None or (fx_node.findtext("./Dimension") or "").strip() != "ATM":
        raise ValueError("MinimalSetup EURGBP ATM volatility config is required")
    if fx_node.findtext("./Calendar") or fx_node.findtext("./DayCounter"):
        raise ValueError("MinimalSetup FX report default requires absent Calendar and DayCounter")
    if fx_node.findtext("./ConventionsID") or fx_node.findtext("./Conventions"):
        raise ValueError("MinimalSetup FX report default conventions require a separate serializer")

    fx = build_minimal_setup_eurgbp_fx_vol(
        engine, None if request else gbp, market_context=market_context)
    eur = build_minimal_setup_actual_eur_basket(
        engine, through_date=date(2040, 2, 5), market_context=market_context)
    gbp_basket = build_minimal_gbp_swaption_basket(gbp, market_context=market_context)
    if len(fx.targets) != 6 or len(eur.basket.instruments) != 11 or len(gbp_basket.targets) != 11:
        raise ValueError("MinimalSetup volatility source targets are incomplete")
    if abs(fx.source_quote_residual) > 1e-15 or any(
            abs(target.target_eur_per_gbp - target.independent_eur_per_gbp) > 1e-12
            for target in fx.targets):
        raise ValueError("FX source volatility did not pass its computed repricing checks")
    if (eur.basket.market_basket.targets[0].volatility_type != "lognormal" or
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
         eur.basket.market_basket.targets[0].instrument.quote.quote_id,
         eur.basket.source_volatility, "ShiftedLognormal"),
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
        hashes = eur.basket.source_hashes if "EUR" in object_id else gbp_basket.source_hashes
        result.append(VolatilityCalibrationObject(
            "irVol", object_id, (quote_id,), (quote,), hashes,
            (("dayCounter", "string", "Actual/365 (Fixed)"),
             ("calendar", "string", calendar), ("isArbitrageFree", "bool", True),
             ("volatilityType", "string", volatility_type)),
        ))
    return tuple(result)
