"""Private request and coverage seam for pricing-scope calibration evidence.

This module deliberately stops before public report publication. It binds the
native companion flag to the active analytic and the resolved pricing market,
then invokes the existing raw-built yield calibration producers only when the
whole requested pricing scope is represented.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.ore_market_selection import ResolvedMarketRole, resolve_market_roles
from ingot.adapters.ore_market_selection import _configuration
from ingot.adapters.ore_input import resolve_pricing_request
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.report_inputs.source_calibration_reports import (
    _bound_sources, _helper_rows,
)
from ingot.adapters.report_inputs.source_calibration_build import (
    CurveCalibrationEvidence, build_source_calibration_evidence,
)
from ingot.adapters.report_inputs.source_calibration_yield import (
    YieldReportSelection, selected_yield_objects, yield_calibration,
)
from ingot.ore_definitions.curves import CurvesRequest
from ingot.reports.market_calibration import YieldCalibration
from ingot.reports.market_calibration_full import CalibrationCashflow
from ingot.domain import Swap

_UNPROJECTED_FAMILIES = {
    "ZeroInflationIndexCurves": "inflationCurve",
    "YYInflationIndexCurves": "inflationCurve",
    "CommodityCurves": "commodityCurve",
    "CommodityVolatilities": "commVol",
    "ZeroInflationCapFloorVolatilities": "cpiVol",
    "YYInflationCapFloorVolatilities": "cpiVol",
}


def _selected_unprojected_families(market_file: Path, role: ResolvedMarketRole) -> tuple[str, ...]:
    """Check selected native sections not yet projected by the role resolver.

    The ordinary role resolver owns all supported object sections. This small
    check covers only inflation/commodity section families that it deliberately
    does not project, following the already-resolved TodayMarket configuration
    and its default fallback rather than scanning unrelated definitions.
    """
    root = ET.parse(market_file).getroot()
    default = _configuration(root, "default") or {}
    chosen = _configuration(root, role.selected_configuration) or {}
    families = set()
    for section, family in _UNPROJECTED_FAMILIES.items():
        identifier = chosen.get(section, default.get(section, "default"))
        nodes = [node for node in root.findall(section) if node.get("id", "default") == identifier]
        if len(nodes) > 1:
            raise ValueError(f"duplicate selected {section} id={identifier!r}")
        if nodes and len(nodes[0]):
            families.add(family)
    return tuple(sorted(families))


def _consumed_swap_yield_selections(role: ResolvedMarketRole, portfolio) -> tuple[YieldReportSelection, ...]:
    """Select the pricing yield objects actually consumed by a plain swap book."""
    if not portfolio or any(not isinstance(trade, Swap) for trade in portfolio):
        raise ValueError("pricing calibration scope supports plain Swap portfolios only")
    currencies = {leg.currency for trade in portfolio for leg in trade.legs}
    if len(currencies) != 1:
        raise ValueError("pricing calibration scope supports one-currency Swap portfolios only")
    required_references: set[str] = set()
    discounting = role.objects["DiscountingCurves"].values
    for currency in currencies:
        selected = discounting.get(currency)
        if selected is None:
            raise ValueError(f"pricing role has no discount curve for consumed currency {currency}")
        required_references.add(selected)
    forwarding = role.objects["IndexForwardingCurves"].values
    for trade in portfolio:
        for leg in trade.legs:
            if leg.leg_type != "float":
                continue
            assert leg.index is not None
            selected = forwarding.get(leg.index)
            if selected is None:
                raise ValueError(f"pricing role has no forwarding curve for consumed index {leg.index}")
            required_references.add(selected)
    selections = selected_yield_objects(role, required_references=frozenset(required_references))
    represented = {selection.reference for selection in selections}
    if represented != required_references:
        missing = sorted(required_references - represented)
        raise ValueError("consumed pricing yield objects are not represented: " + ", ".join(missing))
    return selections


@dataclass(frozen=True, slots=True)
class PricingCalibrationScope:
    """The active ORE request and exact selected market objects for one run."""

    entrypoint: Path
    entrypoint_sha256: str
    asof: date
    active_analytics: tuple[str, ...]
    curves_analytic_active: bool
    calibration_requested: bool
    curves_configuration: str
    calibration_precision: int
    pricing_selector: str
    pricing_role: ResolvedMarketRole
    selections: tuple[YieldReportSelection, ...]
    source_paths: Mapping[str, Path]
    unsupported_families: tuple[str, ...]
    unsupported_pricing_sections: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_paths", MappingProxyType(dict(self.source_paths)))

    @property
    def supported(self) -> bool:
        return (
            self.calibration_requested
            and self.active_analytics == ("cashflow", "npv")
            and not self.curves_analytic_active
            and bool(self.selections)
            and not self.unsupported_families
            and not self.unsupported_pricing_sections
        )

    @property
    def blockers(self) -> tuple[str, ...]:
        blockers = []
        if not self.calibration_requested:
            blockers.append("today's-market calibration output is not requested")
        if self.active_analytics != ("cashflow", "npv"):
            blockers.append("active analytics are outside the NPV plus cashflow scope")
        if self.curves_analytic_active:
            blockers.append("active curves output is outside the private calibration scope")
        if not self.selections:
            blockers.append("active pricing role selects no yield objects")
        if self.unsupported_families:
            blockers.append("selected market contains unrepresented families: "
                            + ", ".join(self.unsupported_families))
        if self.unsupported_pricing_sections:
            blockers.append("active pricing role contains unrepresented sections: "
                            + ", ".join(self.unsupported_pricing_sections))
        return tuple(blockers)


@dataclass(frozen=True, slots=True)
class PricingCalibrationEvidence:
    """Computed in-memory yield evidence; this type owns no output files."""

    scope: PricingCalibrationScope
    details: tuple[YieldCalibration, ...]
    helper_cashflows: tuple[CalibrationCashflow, ...]
    coverage: tuple[dict[str, object], ...]
    source_hashes: tuple[tuple[str, str], ...]


def resolve_pricing_calibration_scope(entrypoint: str | Path, *, paths: OreRunPaths | None = None) -> PricingCalibrationScope:
    """Resolve output flag, analytic activity and active pricing market together.

    `curves.configuration` is retained as metadata but is never used as the
    selected pricing mapping. The native calibration output flag is separate
    from the curves analytic's active flag.
    """
    path = Path(entrypoint).resolve()
    raw = path.read_bytes()
    root, asof, source_paths = _bound_sources(path, raw, run_paths=paths)
    report_request = read_ore_report_request(root)
    active = tuple(sorted(report_request.active_by_name))
    curve_request = report_request.by_name.get("curves")
    if curve_request is None:
        curves_active = False
        calibration_requested = False
        curves_configuration = "default"
        calibration_precision = 8
    else:
        curves_active = curve_request.active
        # Reuse CurvesRequest for its native flag, configuration and precision
        # semantics while retaining the independently parsed active state.
        parameters = dict(curve_request.parameters)
        parameters["active"] = "Y"
        parsed_curves = CurvesRequest.from_parameters(parameters)
        calibration_requested = parsed_curves.output_todays_market_calibration
        curves_configuration = parsed_curves.configuration
        calibration_precision = parsed_curves.todays_market_calibration_precision

    request, roles = resolve_pricing_request(
        path, root=root, paths=paths, analytic_scope=frozenset({"npv", "cashflow"}),
        allow_past_cashflows=True,
    )
    pricing_role = roles["pricing"]
    selected_sections = {"DiscountingCurves", "YieldCurves", "IndexForwardingCurves"}
    unsupported_sections = tuple(sorted(
        section for section, mapping in pricing_role.objects.items()
        if section not in selected_sections and mapping.values
    ))
    unsupported_families = _selected_unprojected_families(source_paths["marketConfigFile"], pricing_role)
    selections = _consumed_swap_yield_selections(pricing_role, request.portfolio)
    return PricingCalibrationScope(
        path, sha256(raw).hexdigest(), asof, active, curves_active,
        calibration_requested, curves_configuration, calibration_precision,
        pricing_role.requested_configuration, pricing_role, selections, dict(source_paths),
        unsupported_families, unsupported_sections,
    )


def build_pricing_scope_yield_evidence(
    scope: PricingCalibrationScope,
) -> PricingCalibrationEvidence:
    """Build only the selected, represented yield detail and helper evidence.

    No report filenames are assigned and no publication state is changed.
    Broad or mixed scopes fail before any valuation or companion construction.
    """
    if not isinstance(scope, PricingCalibrationScope) or not scope.supported:
        reasons = scope.blockers if isinstance(scope, PricingCalibrationScope) else ()
        raise ValueError("pricing calibration scope is not covered: " + "; ".join(reasons))
    hashes = {name: sha256(source.read_bytes()).hexdigest()
              for name, source in scope.source_paths.items()}
    evidence, blockers = build_source_calibration_evidence(
        scope.source_paths, scope.asof, scope.pricing_role, scope.selections,
    )
    if blockers:
        raise ValueError("selected yield calibration evidence is incomplete: "
                         + "; ".join(f"{key}: {value}" for key, value in sorted(blockers.items())))
    details = []
    cashflows = []
    coverage = []
    for selection in scope.selections:
        item: CurveCalibrationEvidence | None = evidence.get(selection.reference)
        if item is None:
            raise ValueError(f"selected yield evidence is missing {selection.reference!r}")
        detail = yield_calibration(selection, item.curve, item.pillars, scope.asof,
                                   no_helpers=item.helper_free)
        expected = {pillar.quote_key: pillar.maturity for pillar in item.pillars}
        groups = tuple(sorted(item.cashflows, key=lambda group: group.pillar_date))
        actual = {group.quote_key for group in groups}
        if (len(actual) != len(groups) or (not item.helper_free and actual != set(expected))
                or any(group.curve_id != selection.curve_id
                       or group.pillar_date != expected.get(group.quote_key)
                       for group in groups)):
            raise ValueError(f"selected helper ledger is incomplete for {selection.reference!r}")
        details.append(detail)
        cashflows.extend(row for group in groups for row in _helper_rows(group))
        coverage.append({
            "reference": selection.reference,
            "quote_status": "COMPUTED",
            "helper_count": len(expected),
            "cashflows_status": "COMPUTED",
            "helper_ledger_count": len(actual),
            "cashflow_rows": sum(len(group.cashflows) for group in groups),
            "helper_free": item.helper_free,
        })
    if sha256(scope.entrypoint.read_bytes()).hexdigest() != scope.entrypoint_sha256:
        raise ValueError("ORE request changed during scoped calibration construction")
    if any(sha256(source.read_bytes()).hexdigest() != hashes[name]
           for name, source in scope.source_paths.items()):
        raise ValueError("source calibration inputs changed during evidence construction")
    return PricingCalibrationEvidence(
        scope, tuple(details), tuple(cashflows), tuple(coverage), tuple(sorted(hashes.items())),
    )
