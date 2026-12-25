"""Route guard for the proved single-swap rates MarketRisk override path."""
from pathlib import Path
from xml.etree import ElementTree as ET


def allow_market_risk_swap_curve_override(ore_xml: Path, root: ET.Element) -> bool:
    """Admit only the typed one-swap rates scope that owns this override."""
    setup = root.find("./Setup")
    if setup is None:
        return False
    values = [node.text or "" for node in setup.findall(
        "./Parameter[@name='curveConfigOverride']")]
    if len(values) != 1 or not values[0].strip():
        return False

    try:
        from ingot.adapters.original_cli_reports import select_original_cli_capability
        from ingot.adapters.ore_curve_inputs import resolve_curve_specs
        from ingot.adapters.ore_input import resolve_pricing_request
        from ingot.adapters.ore_market_snapshot import _selected_mappings
        from ingot.adapters.report_inputs.ore_request import read_ore_report_request
        from ingot.adapters.risk_inputs.market_risk_scope import resolve_rates_scope
        from ingot.adapters.ore_curve_override import overlay_curve_config_override
        from ingot.domain import Swap

        report = read_ore_report_request(root)
        active = set(report.active_by_name)
        if (not {"npv", "sensitivity"} <= active
                or active - {"npv", "cashflow", "curves", "sensitivity"}
                or select_original_cli_capability(ore_xml, root=root) != "market_risk_sensitivity"):
            return False

        request, roles = resolve_pricing_request(
            ore_xml, root=root, analytic_scope=frozenset({"npv", "cashflow"}))
        if (len(request.portfolio) != 1 or not isinstance(request.portfolio[0], Swap)
                or any(leg.currency.upper() != request.context.base_currency
                       for leg in request.portfolio[0].legs)
                or request.portfolio_sources is not None
                or request.market_data_sources is not None
                or request.fixing_data_sources is not None
                or "pricing" not in roles):
            return False

        risk = report.active_by_name["sensitivity"]
        scope = resolve_rates_scope(
            request, risk.parameters, include_cross_dependencies=True,
            pricing_role=roles["pricing"])
        if tuple(scope.selected_trade_ids) != (request.portfolio[0].trade_id,):
            return False

        _role, discounts, forwards, _spots = _selected_mappings(
            request, risk_factor_keys=tuple(shift.key for shift in scope.sensitivity.shifts),
            market_role="pricing", pricing_role=roles["pricing"])
        needed = set(discounts.values()) | set(forwards.values())
        if not needed:
            return False

        base = ET.parse(request.curve_config_file).getroot()
        _overlaid, override_ids = overlay_curve_config_override(
            base, request.curve_config_override_file)
        needed.update(override_ids)
        resolved = {}
        while needed.difference(resolved):
            pending = needed.difference(resolved)
            specs = resolve_curve_specs(request, pending)
            if set(specs) != pending:
                return False
            resolved.update(specs)
            for spec in specs.values():
                if spec.discount_curve_id and spec.discount_curve_id != spec.curve_id:
                    needed.add(spec.discount_curve_id)
                for segment in spec.helper_segments:
                    for dependency in (getattr(segment, "projection_curve", None),
                                       getattr(segment, "projection_curve_pay", None),
                                       getattr(segment, "projection_curve_receive", None)):
                        if dependency and dependency != spec.curve_id:
                            needed.add(dependency)
        request.validate_sources_current()
        return True
    except (OSError, ValueError, ET.ParseError, KeyError, IndexError, TypeError):
        return False


__all__ = ["allow_market_risk_swap_curve_override"]
