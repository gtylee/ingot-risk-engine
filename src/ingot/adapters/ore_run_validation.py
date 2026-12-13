"""Run configuration checks for the bounded deterministic ORE input slice."""
from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET

from ingot.errors import MarketSelectionError
from .ore_market_selection import resolve_market_roles


class UnsupportedRunConfiguration(ValueError):
    """A selected raw run setting is not represented by INGOT."""


def _parameters(parent: ET.Element, label: str) -> dict[str, str]:
    result: dict[str, str] = {}
    if any(child.tag != "Parameter" for child in parent):
        raise UnsupportedRunConfiguration(f"{label} contains an unrepresented field")
    for node in parent.findall("./Parameter"):
        name = node.get("name", "").strip()
        if (not name or name in result or node.attrib != {"name": name}
                or list(node)):
            raise UnsupportedRunConfiguration(f"{label} has an empty or duplicate parameter {name!r}")
        result[name] = (node.text or "").strip()
    return result


def validate_run_configuration(root: ET.Element, input_dir: Path, output_dir: Path,
                               *, analytic_scope: frozenset[str] | None = None) -> None:
    setup = root.find("Setup")
    markets = root.find("Markets")
    analytics = root.find("Analytics")
    if setup is None or markets is None or analytics is None:
        raise UnsupportedRunConfiguration("Setup, Markets and Analytics are required")
    setup_values = _parameters(setup, "Setup")
    market_values = _parameters(markets, "Markets")
    if not market_values.get("pricing"):
        raise UnsupportedRunConfiguration("Markets pricing selector is required")
    market_file = (input_dir / setup_values.get("marketConfigFile", "")).resolve()
    try:
        resolve_market_roles(root, market_file)
    except MarketSelectionError as exc:
        raise UnsupportedRunConfiguration(str(exc)) from exc
    observation_model = setup_values.get("observationModel", "Disable").lower()
    if observation_model not in {"disable", "none"}:
        raise UnsupportedRunConfiguration("observationModel must be Disable or None for deterministic pricing")
    if output_dir == input_dir or output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise UnsupportedRunConfiguration("outputPath must be separate from raw Input")
    seen_kinds: set[str] = set()
    seen_destinations: set[str] = set()
    for analytic in analytics.findall("Analytic"):
        kind = analytic.get("type", "").strip()
        values = _parameters(analytic, f"analytic {kind!r}")
        active = values.get("active", "N").upper()
        if active not in {"Y", "N"}:
            raise UnsupportedRunConfiguration(f"analytic {kind!r} active flag must be Y or N")
        if active != "Y":
            continue
        if kind in seen_kinds:
            raise UnsupportedRunConfiguration(f"duplicate active analytic {kind!r}")
        seen_kinds.add(kind)
        if analytic_scope is not None and kind not in analytic_scope:
            continue
        if kind not in (analytic_scope if analytic_scope is not None else {"npv", "cashflow"}):
            raise UnsupportedRunConfiguration(f"active analytic {kind!r} is outside the initial pricing slice")
        active_market_risk = any(
            (item.get("type") or "").strip() == "sensitivity"
            and (item.findtext("./Parameter[@name='active']") or "N").strip().upper() == "Y"
            for item in analytics.findall("./Analytic")
        )
        npv_additional_parameters = (
            {"additionalResults", "additionalResultsReportPrecision"}
            if kind == "npv" and active_market_risk else set()
        )
        allowed = {"active", "outputFileName"} | (
            ({"baseCurrency"} | npv_additional_parameters) if kind == "npv" else set())
        extras = set(values) - allowed
        if extras:
            raise UnsupportedRunConfiguration(f"unrepresented active {kind} parameter(s): {sorted(extras)}")
        if kind == "npv" and active_market_risk:
            additional = values.get("additionalResults", "N").upper()
            if additional not in {"Y", "N", "TRUE", "FALSE", "1", "0"}:
                raise UnsupportedRunConfiguration("npv/additionalResults must be Y or N")
            precision = values.get("additionalResultsReportPrecision", "")
            if precision and (not precision.isdecimal() or int(precision) > 1000):
                raise UnsupportedRunConfiguration(
                    "npv/additionalResultsReportPrecision must be a nonnegative integer")
        filename = values.get("outputFileName", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.csv", filename):
            raise UnsupportedRunConfiguration(f"invalid {kind} report destination {filename!r}")
        folded = filename.casefold()
        if folded in seen_destinations:
            raise UnsupportedRunConfiguration(f"active reports share destination {filename!r}")
        seen_destinations.add(folded)
    # Neither supported analytic consumes the sensitivity market selector or
    # ORE's observation notifications. Active unsupported analytics fail above.
    selected_active = seen_kinds.intersection(analytic_scope) if analytic_scope is not None else seen_kinds
    if observation_model == "none" and not selected_active:
        raise UnsupportedRunConfiguration("observationModel None requires a supported active pricing analytic")


def validate_pricing_engines(setup: ET.Element, input_dir: Path, trade_types: set[str], *,
                             allow_external: bool = False,
                             external_root: Path | None = None) -> None:
    values = _parameters(setup, "Setup")
    if "pricingEnginesFile" not in values:
        if "CapFlooredOvernightIndexedCouponLeg" in trade_types:
            raise UnsupportedRunConfiguration("overnight cap/floor requires explicit pricingEnginesFile")
        return
    configured = values["pricingEnginesFile"]
    if not configured:
        raise UnsupportedRunConfiguration("pricingEnginesFile cannot be empty")
    path = (input_dir / configured).resolve()
    if (not path.is_relative_to(input_dir)
            and not (allow_external and external_root is not None
                     and path.is_relative_to(external_root.resolve()))):
        raise UnsupportedRunConfiguration("pricingEnginesFile must stay inside raw Input")
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedRunConfiguration(f"cannot read pricingEnginesFile: {exc}") from exc
    if root.tag != "PricingEngines":
        raise UnsupportedRunConfiguration("pricingEnginesFile root must be PricingEngines")
    products: dict[str, ET.Element] = {}
    for product in root.findall("Product"):
        kind = product.get("type", "")
        if not kind:
            raise UnsupportedRunConfiguration("pricing engine Product has an empty type")
        if kind not in trade_types:
            continue
        if kind in products:
            raise UnsupportedRunConfiguration(f"duplicate pricing engine Product {kind!r}")
        products[kind] = product
    expected = {"Swap": ("DiscountedCashflows", "DiscountingSwapEngine"),
                "FxForward": ("DiscountedCashflows", "DiscountingFxForwardEngine"),
                "EquityForward": ("DiscountedCashflows", "DiscountingEquityForwardEngine"),
                "EquityOption": ("BlackScholesMerton", "AnalyticEuropeanEngine"),
                "CapFloor": ("IborCapModel", "IborCapEngine"),
                "CapFlooredOvernightIndexedCouponLeg": ("BlackOrBachelier", "BlackOvernightIndexedCouponPricer")}
    for kind in trade_types:
        product = products.get(kind)
        if product is None or kind not in expected:
            raise UnsupportedRunConfiguration(f"pricingEnginesFile lacks supported Product {kind}")
        tags = [child.tag for child in product]
        if set(tags) - {"Model", "ModelParameters", "Engine", "EngineParameters"} or len(tags) != len(set(tags)):
            raise UnsupportedRunConfiguration(f"unrepresented {kind} pricing engine fields")
        model, engine = expected[kind]
        if ((product.findtext("Model") or "").strip(), (product.findtext("Engine") or "").strip()) != (model, engine):
            raise UnsupportedRunConfiguration(f"unsupported pricing engine for {kind}")
        if product.find("ModelParameters") is not None and (
                list(product.find("ModelParameters")) or
                (product.find("ModelParameters").text or "").strip()):
            raise UnsupportedRunConfiguration(f"unrepresented {kind} engine parameters")
        engine_parameters = product.find("EngineParameters")
        if engine_parameters is not None and (
                list(engine_parameters) or (engine_parameters.text or "").strip()):
            if kind not in {"FxForward", "Swap"} or len(engine_parameters) != 1:
                raise UnsupportedRunConfiguration(f"unrepresented {kind} engine parameters")
            parameter = engine_parameters[0]
            if (parameter.tag != "Parameter" or set(parameter.attrib) != {"name"}
                    or parameter.get("name") != "SensitivityTemplate"
                    or not (parameter.text or "").strip() or list(parameter)):
                raise UnsupportedRunConfiguration(f"unrepresented {kind} engine parameters")
