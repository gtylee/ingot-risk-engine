"""Bounded lazy Today's Market equity demand for the ordinary Exposure report."""
from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

from ingot.adapters.ore_equity_source_xml import optional_text, source_boolean, unique_node
from ingot.adapters.ore_market_selection import resolve_pricing_configuration


@dataclass(frozen=True, slots=True)
class EquityReportSelection:
    name: str
    dividend_reference: str
    volatility_reference: str | None


@dataclass(frozen=True, slots=True)
class EquityReportDemand:
    selected: tuple[EquityReportSelection, ...] = ()
    blockers: tuple[str, ...] = ()

    @property
    def requested(self) -> bool:
        return bool(self.selected or self.blockers)


def _setup_value(run: ET.Element, name: str, *, default: str = "") -> str:
    node = unique_node(run, f"./Setup/Parameter[@name='{name}']")
    if node is None:
        return default
    if set(node.attrib) != {"name"} or len(node):
        raise ValueError(f"equity source Setup {name} must be a simple parameter")
    return (node.text or "").strip()


def _names(section: ET.Element | None, child: str) -> frozenset[str]:
    if section is None:
        return frozenset()
    names = tuple((node.text or "").strip() for node in section)
    if (section.attrib or any(node.tag != child or node.attrib or len(node) for node in section)
            or not all(names) or len(set(names)) != len(names)):
        raise ValueError(f"invalid or duplicate ORE equity {child} demand")
    return frozenset(names)


def _model_vol_names(model: ET.Element, names: frozenset[str]) -> frozenset[str]:
    if not names:
        return frozenset()
    templates = unique_node(model, "EquityModels")
    if templates is None:
        raise ValueError("equity model consumers lack EquityModels")
    calibrate = {}
    for node in templates:
        name = node.get("name", "").strip()
        if node.tag != "CrossAssetLGM" or not name or name in calibrate:
            raise ValueError("unsupported or ambiguous ORE equity model template")
        # Dormant model templates cannot demand market objects.
        calibrate[name] = node
    active = set()
    for name in names:
        selected = calibrate.get(name, calibrate.get("default"))
        if selected is None:
            raise ValueError(f"equity model consumer {name} has no selected model template")
        sigma = unique_node(selected, "Sigma")
        if sigma is None:
            raise ValueError(f"equity model consumer {name} has no selected Sigma")
        if source_boolean(optional_text(sigma, "Calibrate", default="true"), "equity Sigma/Calibrate"):
            active.add(name)
    return frozenset(active)


def _physical(role, section: str, name: str, prefix: str) -> str:
    if role.requested_configuration != role.selected_configuration:
        raise ValueError(f"{name}: unresolved requested equity market role {role.requested_configuration!r}")
    reference = role.objects[section].values.get(name, "")
    parts = reference.split("/")
    if len(parts) != 3 or parts[0] != prefix or len(parts[1]) != 3 or not parts[2]:
        raise ValueError(f"{name}: missing or invalid {section} physical source in {role.selected_configuration}")
    return reference


def equity_report_demand(assembly, run: ET.Element, simulation: ET.Element, *, bound_calendars: bool = False) -> EquityReportDemand:
    """Select only model/scenario-consumed objects, never every declared object.

    Exact common-role physical bindings are covered. If active role bindings
    diverge, the native built-object inventory can include multiple objects
    behind the same logical name; do not manufacture a default replacement.
    """
    model = unique_node(simulation, "CrossAssetModel")
    market = unique_node(simulation, "Market")
    if model is None or market is None:
        raise ValueError("equity report needs the source cross-asset model and scenario market")
    model_names = _names(unique_node(model, "Equities"), "Equity")
    scenario_names = _names(unique_node(market, "Equities/Names"), "Name")
    scenario_vol = _names(unique_node(market, "EquityVolatilities/Names"), "Name")
    names = model_names | scenario_names | scenario_vol
    default = resolve_pricing_configuration(assembly.source_files["marketConfigFile"], "default")
    if not source_boolean(_setup_value(run, "lazyMarketBuilding", default="true"),
                          "lazyMarketBuilding"):
        if names or any(default.objects[s].values for s in ("EquityCurves", "EquityVolatilities")):
            return EquityReportDemand(blockers=("eager Today's Market equity consumer inventory is unsupported",))
        return EquityReportDemand()
    if not names:
        return EquityReportDemand()
    if _setup_value(run, "dividendDataFile"):
        return EquityReportDemand(blockers=("announced-dividend source files are outside scoped equity calibration",))
    if "calendarAdjustment" in assembly.source_files and not bound_calendars:
        return EquityReportDemand(blockers=("custom calendar adjustments are outside scoped equity calibration",))
    if set(assembly.product_types) - {"Swap", "FxForward", "ForwardRateAgreement", "CapFloor", "Swaption",
                                       "CallableSwap", "FxOption"}:
        return EquityReportDemand(blockers=("equity pricing and other trade-driven market demand are unsupported",))
    if set(assembly.report_request.active_by_name) - {"npv", "cashflow", "curves", "simulation", "xva"}:
        return EquityReportDemand(blockers=("additional analytic equity market demand is unsupported",))
    model_vol = _model_vol_names(model, model_names)
    model_role = assembly.roles.get("eqcalibration")
    scenario_role = assembly.roles.get("simulation")
    if scenario_role is None:
        return EquityReportDemand(blockers=("equity scenario market selection is unavailable",))
    eq_cal = model_role.selector if model_role is not None else default
    sim = scenario_role.selector
    # Native uses the same yieldCurve wire family and deduplicates short
    # IDs across discount, yield, dividend and index objects.
    nominal_report_ids = {
        ref.rsplit("/", 1)[-1]
        for title in ("DiscountingCurves", "YieldCurves", "IndexForwardingCurves")
        for ref in default.objects[title].values.values()
    }
    selected, blockers = [], []
    for name in sorted(names):
        try:
            eq_roles = ([(eq_cal, "equity calibration")] if name in model_names else [])
            if name in scenario_names | scenario_vol:
                eq_roles.append((sim, "scenario market"))
            dividend = _physical(default, "EquityCurves", name, "Equity")
            if dividend.rsplit("/", 1)[-1] in nominal_report_ids:
                raise ValueError(f"{name}: equity dividend shares a native yieldCurve report identity")
            for role, label in eq_roles:
                if _physical(role, "EquityCurves", name, "Equity") != dividend:
                    raise ValueError(f"{name}: {label} physical equity differs from the default report binding")
            volatility = None
            if name in model_vol | scenario_vol:
                vol_roles = ([eq_cal] if name in model_vol else []) + ([sim] if name in scenario_vol else [])
                refs = {_physical(role, "EquityVolatilities", name, "EquityVolatility") for role in vol_roles}
                if len(refs) != 1:
                    raise ValueError(f"{name}: equity volatility roles resolve to different physical surfaces")
                volatility = next(iter(refs))
                if volatility.split("/")[1:] != [dividend.split("/")[1], name]:
                    raise ValueError(f"{name}: equity volatility does not use the exact source underlying and currency")
            selected.append(EquityReportSelection(name, dividend, volatility))
        except ValueError as exc:
            blockers.append(str(exc))
    if len({x.dividend_reference.rsplit("/", 1)[-1] for x in selected}) != len(selected):
        raise ValueError("equity report default mappings share ambiguous report identities")
    return EquityReportDemand(tuple(selected), tuple(blockers))
