"""Enumerate the bounded native PRICING → XVA Today's Market demand."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_equity_source_xml import source_boolean, unique_node
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.ore_index_inputs import index_override
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_trade_input import _use_at_par_coupons_curves
from ingot.adapters.report_inputs.source_calibration_capture import CalibrationFamily, CalibrationObject
from ingot.adapters.report_inputs.source_calibration_yield import selected_yield_objects
from ingot.adapters.report_inputs.source_calibration_marginal_scope import validate_trailing_model_scope
from ingot.adapters.report_inputs.source_commodity_calibration_demand import commodity_demands, commodity_reference
from ingot.adapters.report_inputs.source_equity_demand import equity_report_demand
from ingot.adapters.report_inputs.source_volatility_selection import select_model_volatilities, select_simulation_volatilities
from ingot.ore_definitions.curves import _selected_columns


# These are scoped native consumer controls, not a list of object IDs,
# configured currencies, or a restriction on unused TodayMarket definitions.
_MARKET_GROUPS = frozenset({
    "BaseCurrency", "Currencies", "YieldCurves", "Indices", "SwapIndices", "DefaultCurves",
    "Equities", "Commodities", "SwaptionVolatilities", "CapFloorVolatilities", "FxVolatilities",
    "EquityVolatilities", "CommodityVolatilities", "AggregationScenarioDataCurrencies",
    "AggregationScenarioDataIndices",
})
_SETUP_FIELDS = frozenset({
    "asofDate", "inputPath", "outputPath", "logFile", "logMask", "nThreads", "portfolioFile",
    "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile", "fixingDataFile",
    "pricingEnginesFile", "baseCurrency", "observationModel", "lazyMarketBuilding", "entireMarket",
    "implyTodaysFixings", "useAtParCouponsCurves", "useAtParCouponsTrades", "continueOnError",
})
_ANALYTICS = frozenset({"npv", "cashflow", "curves", "simulation", "xva"})
_LINEAR_TRADES = frozenset({"Swap", "FxForward", "ForwardRateAgreement"})
_CURVE_ROLES = {
    "DiscountingCurves": "discount", "YieldCurves": "yield", "IndexForwardingCurves": "index",
}


@dataclass(frozen=True, slots=True)
class CalibrationDemandPlan:
    pricing: tuple[CalibrationObject, ...]
    xva: tuple[CalibrationObject, ...]

    def __post_init__(self):
        objects = (*self.pricing, *self.xva)
        if (not self.pricing or len(set(objects)) != len(objects)
                or len({item.wire_key for item in objects}) != len(objects)):
            raise ValueError("native calibration physical objects collide on a report wire identity")


def _native_run_scope(assembly: ExposureMarketAssembly, run: ET.Element) -> None:
    active = assembly.report_request.active_by_name
    if not {"npv", "curves", "simulation", "xva"} <= set(active) <= _ANALYTICS:
        raise ValueError("canonical calibration requires active PRICING NPV/curves and XVA simulation")
    if not assembly.product_types or not set(assembly.product_types) <= _LINEAR_TRADES:
        raise ValueError("portfolio-demanded calibration beyond ordinary swaps, FX forwards and FRA is unsupported")
    if assembly.curves_request is None or assembly.curves_request.configuration != "default":
        raise ValueError("canonical calibration requires PRICING to build the exact default curves-report mappings")
    setup = unique_node(run, "Setup")
    if setup is None:
        raise ValueError("calibration requires native Setup")
    values = {}
    for item in setup:
        key = item.get("name", "")
        if item.tag != "Parameter" or item.attrib.keys() != {"name"} or len(item) or not key or key in values:
            raise ValueError("ambiguous native calibration Setup")
        values[key] = (item.text or "").strip()
    extra = sorted(set(values) - _SETUP_FIELDS)
    if extra:
        raise ValueError(f"unrepresented calibration Setup controls: {extra}")
    if (not source_boolean(values.get("lazyMarketBuilding", "true"), "lazyMarketBuilding")
            or source_boolean(values.get("entireMarket", "false"), "entireMarket")):
        raise ValueError("canonical calibration does not enumerate eager or entire-market objects")
    if (values.get("observationModel", "None") not in {"None", "Disable"}
            or source_boolean(values.get("implyTodaysFixings", "false"), "implyTodaysFixings")
            or not _use_at_par_coupons_curves(setup)):
        raise ValueError("canonical calibration requires default fixing/at-par clocks and None/Disable observation")
    for name in ("continueOnError", "useAtParCouponsTrades"):
        if name in values:
            source_boolean(values[name], name)
    if "nThreads" in values and (not values["nThreads"].isascii()
            or not values["nThreads"].isdecimal() or int(values["nThreads"]) < 1):
        raise ValueError("invalid native thread count")
    if source_boolean(active["xva"].parameter("cvaSensi", "N"), "xva cvaSensi"):
        raise ValueError("nested CVA sensitivity adds unrepresented calibration demand")
    for name, bound in assembly.roles.items():
        if bound.selector.requested_configuration != bound.selector.selected_configuration:
            raise ValueError(f"unresolved explicit {name} calibration market configuration")


def _pricing_demand(assembly, market_bytes: bytes, default) -> tuple[CalibrationObject, ...]:
    columns = _selected_columns(market_bytes, "default")
    if columns != assembly.curve_columns:
        raise ValueError("PRICING curves report differs from source calibration demand")
    for section, role in _CURVE_ROLES.items():
        mappings = {key: ref for kind, key, ref in columns if kind == role}
        if mappings != default.objects[section].values:
            raise ValueError(f"PRICING curves lookups do not cover the exact default {section}")
    conventions = ET.parse(assembly.source_files["conventionsFile"]).getroot()
    selections = selected_yield_objects(default)
    refs = {x.reference for x in selections}
    if any(index_override(conventions, key, allow_overnight=True)
           for kind, key, _ in columns if kind == "index"):
        raise ValueError("native report index forward conventions differ from supported default index conventions")
    for name, bound in assembly.roles.items():
        for section in _CURVE_ROLES:
            selected = bound.selector.objects[section].values
            if set(selected.values()) - refs:
                raise ValueError(f"role {name} has nominal curve sources outside the default report closure")
            if (section == "IndexForwardingCurves" and selected != default.objects[section].values):
                raise ValueError(f"role {name} resolves different native report index mappings")

    cpi = tuple(ref for kind, name, ref in columns if kind == "inflation"
                and ref.split("/")[:2] == ["Inflation", name])
    if len(cpi) != sum(kind == "inflation" for kind, _, _ in columns):
        raise ValueError("zero-inflation default curve aliases are outside canonical scope")
    return (
        *(CalibrationObject(CalibrationFamily.NOMINAL, item.reference) for item in selections),
        *(CalibrationObject(CalibrationFamily.CPI, ref) for ref in sorted(cpi)),
    )


def _axis(node: ET.Element, axis: str, *, allow_empty: bool = False, periods: bool = True) -> None:
    child = unique_node(node, axis)
    if child is None or child.attrib or len(child):
        raise ValueError(f"{node.tag}: native {axis} must be a single default source axis")
    raw = (child.text or "").strip()
    if not raw:
        if allow_empty:
            return
        raise ValueError(f"{node.tag}: missing native {axis}")
    values = tuple(value.strip() for value in raw.split(","))
    if periods:
        if any(ql.Period(value).length() <= 0 for value in values):
            raise ValueError(f"{node.tag}: invalid native {axis}")
    elif not all(isfinite(float(value)) for value in values):
        raise ValueError(f"{node.tag}: invalid native {axis}")


def _scenario_key_scope(market: ET.Element) -> None:
    # Pinned ORE concatenates native Keys and legacy Currencies for these
    # sections. A second selector list cannot be silently dropped, even if
    # all objects from the old list built successfully.
    for group, selector in (
        ("SwaptionVolatilities", "Currencies"), ("CapFloorVolatilities", "Currencies"),
        ("FxVolatilities", "CurrencyPairs"), ("Equities", "Names"),
        ("EquityVolatilities", "Names"), ("Commodities", "Names"),
        ("CommodityVolatilities", "Names"),
    ):
        node = unique_node(market, group)
        if node is None:
            continue
        if node.find("Keys") is not None:
            raise ValueError(f"{group}: additional native Keys consumers are outside bounded calibration")
        ids = unique_node(node, selector)
        if ids is None or not len(ids) or ids.attrib:
            raise ValueError(f"{group}: canonical calibration requires an explicit nonempty {selector} list")
        sim_flag = unique_node(node, "SimulateDividendYield" if group == "Equities" else "Simulate")
        if sim_flag is None and group in {"EquityVolatilities", "CommodityVolatilities"}:
            raise ValueError(f"{group}: required native Simulate flag is missing")
        if sim_flag is not None:
            simulate = source_boolean((sim_flag.text or "").strip(), f"{group} Simulate")
            if group.endswith("Volatilities") and simulate:
                raise ValueError(f"{group}: simulated volatility market demand is outside canonical scope")
        if group in {"SwaptionVolatilities", "FxVolatilities", "EquityVolatilities"}:
            _axis(node, "Expiries")
        if group == "SwaptionVolatilities":
            _axis(node, "Terms")
        if group == "CapFloorVolatilities":
            _axis(node, "Expiries", allow_empty=True)
            _axis(node, "Strikes", allow_empty=True, periods=False)
        if group == "Equities":
            _axis(node, "DividendTenors")
        if group == "Commodities":
            _axis(node, "Tenors", allow_empty=True)
        if group == "CommodityVolatilities":
            for item in ids:
                if item.tag != "Name" or item.attrib.keys() != {"id"}:
                    raise ValueError("invalid native commodity volatility selector")
                _axis(item, "Expiries")
                if item.find("Moneyness") is not None:
                    _axis(item, "Moneyness", allow_empty=True, periods=False)


def _xva_demand(assembly, run, simulation_raw: bytes, market_root) -> tuple[CalibrationObject, ...]:
    simulation = ET.fromstring(simulation_raw)
    market = unique_node(simulation, "Market")
    if market is None:
        raise ValueError("XVA calibration requires an explicit Scenario Market")
    market_groups = tuple(child.tag for child in market)
    unsupported = sorted(set(market_groups) - _MARKET_GROUPS)
    if unsupported or len(set(market_groups)) != len(market_groups):
        raise ValueError(f"scenario market calibration consumers are unrepresented/ambiguous: {unsupported}")
    _scenario_key_scope(market)
    model = unique_node(simulation, "CrossAssetModel")
    if model is None:
        raise ValueError("XVA calibration requires an explicit cross-asset model")
    for name in ("CreditNames", "InflationIndices", "InflationIndexModels", "CreditStates"):
        node = unique_node(model, name)
        if node is not None and (len(node) or (node.text or "").strip()):
            raise ValueError(f"XVA calibration model demand {name} is outside the bounded scope")
    roles = {name: value.selector for name, value in assembly.roles.items()}
    sim_role = roles["simulation"]

    equity = equity_report_demand(assembly, run, simulation)
    if equity.blockers:
        raise ValueError("; ".join(equity.blockers))
    commodity = commodity_demands(simulation, market_configuration=sim_role.selected_configuration)
    # Two logical names selecting one commodity object is ambiguous under
    # native auto-conversion/default lookup; duplicate uses of the same name
    # across model and scenario are harmless.
    commodity_names: dict[CalibrationObject, set[str]] = {}
    for demand in commodity:
        key = CalibrationObject(
            CalibrationFamily.COMMODITY if demand.section == "CommodityCurves" else CalibrationFamily.COMMODITY_VOL,
            commodity_reference(market_root, demand))
        commodity_names.setdefault(key, set()).add(demand.name)
    if any(len(names) != 1 for names in commodity_names.values()):
        raise ValueError("ambiguous native commodity calibration source aliases")

    model_equities = {(item.text or "").strip() for item in model.findall("Equities/Equity")}
    model_commodities = {(item.text or "").strip() for item in model.findall("Commodities/Commodity")}
    validate_trailing_model_scope(
        model, equity_currencies={item.name: item.dividend_reference.split("/")[1]
                                  for item in equity.selected if item.name in model_equities},
        commodity_currencies={name: key.reference.split("/")[1] for key, names in commodity_names.items()
                              if key.family is CalibrationFamily.COMMODITY for name in names & model_commodities},
    )

    vol, blockers = select_simulation_volatilities(market, sim_role)
    if blockers:
        raise ValueError("; ".join(f"{family}: {reason}" for family, reason in blockers))
    bound = assembly.ccs_calibration_market
    vol += select_model_volatilities(simulation_raw, asof=assembly.asof, roles=roles,
                                    requests=None if bound is None else bound.requests)
    vol_objects: dict[CalibrationObject, set[str]] = {}
    for demand in vol:
        selection = demand.selection
        kind = CalibrationFamily.FX_VOL if selection.object_type == "FxVolatilities" else CalibrationFamily.IR_VOL
        key = CalibrationObject(kind, selection.object_reference)
        vol_objects.setdefault(key, set()).add(selection.object_key)
    # Native swaption volatility supports multiple keys selecting the
    # identical physical surface (including explicit cross-ccy use). The
    # shared builder verifies each role's swap-index dependencies. A cap/floor
    # or FX alias has no such cross-key binding.
    if any(len(aliases) != 1 and not key.reference.startswith("SwaptionVolatility/")
           for key, aliases in vol_objects.items()):
        raise ValueError("ambiguous native volatility calibration source aliases")

    # PRICING already owns all default nominal yield keys, including all
    # native index aliases. Equity dividends then precede the extra physical
    # map families within the XVA producer.
    dividends = tuple(CalibrationObject(CalibrationFamily.DIVIDEND, item.dividend_reference)
                      for item in sorted(equity.selected, key=lambda item: item.name))
    eqvols = tuple(CalibrationObject(CalibrationFamily.EQUITY_VOL, item.volatility_reference)
                   for item in equity.selected if item.volatility_reference is not None)
    extras = set(commodity_names) | set(vol_objects) | set(eqvols)
    groups = (CalibrationFamily.COMMODITY, CalibrationFamily.FX_VOL, CalibrationFamily.EQUITY_VOL,
              CalibrationFamily.COMMODITY_VOL, CalibrationFamily.IR_VOL)
    return (*dividends, *(item for kind in groups for item in sorted(
        (item for item in extras if item.family is kind), key=lambda item: item.reference)))


def plan_source_calibration(assembly: ExposureMarketAssembly) -> CalibrationDemandPlan:
    """Build an independent expected inventory from actual analytic lookups."""
    assembly.assert_sources_unchanged()
    run = ET.parse(assembly.entrypoint).getroot()
    _native_run_scope(assembly, run)
    market_path = assembly.source_files["marketConfigFile"]
    market = market_path.read_bytes()
    default = resolve_pricing_configuration(market_path, "default")
    pricing = _pricing_demand(assembly, market, default)
    xva = _xva_demand(assembly, run, assembly.source_files["simulationFile"].read_bytes(), ET.fromstring(market))
    assembly.assert_sources_unchanged()
    return CalibrationDemandPlan(pricing, xva)
