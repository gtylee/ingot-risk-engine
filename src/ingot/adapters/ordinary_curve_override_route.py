"""Route guard for the proved ordinary one-swap curve override path."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.domain import Swap


def allow_ordinary_swap_curve_override(ore_xml: Path, root: ET.Element, *,
                                      paths: OreRunPaths | None = None) -> bool:
    """Admit only one deterministic swap with NPV and cashflow reports."""
    setup = root.find("./Setup")
    if setup is None:
        return False
    values = [node.text or "" for node in setup.findall("./Parameter[@name='curveConfigOverride']")]
    if not values:
        return False
    if len(values) != 1 or not values[0].strip():
        return False
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request
    from ingot.adapters.ore_input import resolve_pricing_request
    try:
        report = read_ore_report_request(root)
        if set(report.active_by_name) != {"npv", "cashflow"}:
            return False
        request, _ = resolve_pricing_request(ore_xml, root=root, paths=paths)
    except (OSError, ValueError, ET.ParseError):
        return False
    return (len(request.portfolio) == 1 and isinstance(request.portfolio[0], Swap)
            and request.portfolio_sources is None
            and request.market_data_sources is None
            and request.fixing_data_sources is None)
