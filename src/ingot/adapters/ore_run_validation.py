"""Run configuration checks for the bounded deterministic ORE input slice."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Mapping
import xml.etree.ElementTree as ET

from ingot.adapters.ore_xml import bind_sensitivity_switches
from ingot.errors import MarketSelectionError
from ingot.market_types import ResolvedMarketRole
from .ore_market_selection import resolve_market_roles


class UnsupportedRunConfiguration(ValueError):
    """A selected raw run setting is not represented by INGOT."""


def npv_additional_results_disabled(kind: str, values: Mapping[str, str]) -> bool:
    """Return whether an explicit NPV additional-results flag is an ORE no-op."""
    return kind == "npv" and values.get("additionalResults") == "N"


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
    return bind_sensitivity_switches(parent, result)


def validate_run_configuration(root: ET.Element, input_dir: Path, output_dir: Path,
                               *, analytic_scope: frozenset[str] | None = None,
                               allow_past_cashflows: bool = False,
                               ) -> tuple[Mapping[str, ResolvedMarketRole], dict[str, str], str | None]:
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
        roles = resolve_market_roles(root, market_file)
    except MarketSelectionError as exc:
        raise UnsupportedRunConfiguration(str(exc)) from exc
    observation_model = setup_values.get("observationModel", "Disable").lower()
    if observation_model not in {"disable", "none"}:
        raise UnsupportedRunConfiguration("observationModel must be Disable or None for deterministic pricing")
    if output_dir == input_dir or output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise UnsupportedRunConfiguration("outputPath must be separate from raw Input")
    seen_kinds: set[str] = set()
    reports: dict[str, str] = {}
    base_currency = setup_values.get("baseCurrency") or None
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
        allowed = {"active", "outputFileName"} | ({"baseCurrency"} if kind == "npv" else set())
        if npv_additional_results_disabled(kind, values):
            allowed.add("additionalResults")
        if kind == "cashflow" and allow_past_cashflows:
            allowed.add("includePastCashflows")
        extras = set(values) - allowed
        if extras:
            raise UnsupportedRunConfiguration(f"unrepresented active {kind} parameter(s): {sorted(extras)}")
        if kind == "cashflow" and values.get("includePastCashflows", "N") not in (
                {"N", "Y"} if allow_past_cashflows else {"N"}):
            raise UnsupportedRunConfiguration(
                "cashflow includePastCashflows supports only 'N'"
                + (" or 'Y' on the ordinary swap cashflow-report route" if allow_past_cashflows else ""))
        filename = values.get("outputFileName", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.csv", filename):
            raise UnsupportedRunConfiguration(f"invalid {kind} report destination {filename!r}")
        if filename.casefold() in {name.casefold() for name in reports.values()}:
            raise UnsupportedRunConfiguration(f"active reports share destination {filename!r}")
        reports[kind] = filename
        if kind == "npv" and base_currency is None:
            base_currency = values.get("baseCurrency") or None
    # Neither supported analytic consumes the sensitivity market selector or
    # ORE's observation notifications. Active unsupported analytics fail above.
    if observation_model == "none" and not reports:
        raise UnsupportedRunConfiguration("observationModel None requires a supported active pricing analytic")
    return roles, reports, base_currency.upper() if base_currency else None


def resolve_ordinary_swap_payment_policy(setup: ET.Element, *, swaps_only: bool) -> bool:
    """Resolve ORE's effective on-date policy for the ordinary swap slice."""
    def option(name: str) -> bool | None:
        value = (setup.findtext(f"./Parameter[@name='{name}']") or "").strip()
        if not value:
            return None
        # Pinned ORE's parseBool vocabulary; values are not generally case-folded.
        if value in {"Y", "YES", "TRUE", "True", "true", "1"}:
            return True
        if value in {"N", "NO", "FALSE", "False", "false", "0"}:
            return False
        raise UnsupportedRunConfiguration(f"ordinary Setup/{name} must be an ORE boolean")

    today = option("includeTodaysCashFlows")
    reference = option("includeReferenceDateEvents")
    # An explicitly false cashflow flag overrides the reference-date event
    # setting in ORE's tested swap route. Do not infer that for other products.
    if not swaps_only:
        if today is True:
            raise UnsupportedRunConfiguration(
                "ordinary Setup/includeTodaysCashFlows=Y is supported only for swap portfolios")
        if reference is True:
            raise UnsupportedRunConfiguration(
                "ordinary Setup/includeReferenceDateEvents=Y is supported only for swap portfolios")
    return today if today is not None else reference is True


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
