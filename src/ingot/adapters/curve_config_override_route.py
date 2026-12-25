"""Select the source-bounded routes that consume curveConfigOverride."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ordinary_curve_override_route import allow_ordinary_swap_curve_override


def allow_supported_curve_config_override(ore_xml: Path, root: ET.Element) -> bool:
    if allow_ordinary_swap_curve_override(ore_xml, root):
        return True
    from ingot.adapters.market_risk_curve_override_route import (
        allow_market_risk_swap_curve_override,
    )
    return allow_market_risk_swap_curve_override(ore_xml, root)


__all__ = ["allow_supported_curve_config_override"]
