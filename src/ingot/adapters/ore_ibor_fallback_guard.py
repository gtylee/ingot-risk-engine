"""Fail closed for the proven active ORE Ibor fallback route.

The ordinary NPV path does not apply Setup/iborFallbackConfig to vanilla
floating coupons. Keep this guard narrow: reject only a selected
USD-LIBOR-3M -> USD-SOFR rule and read its switch date from the source XML.
"""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.domain import Swap
from ingot.errors import UnsupportedInputError
from .ore_xml import _param, _resolve


_PROVEN_ORIGIN = "USD-LIBOR-3M"
_PROVEN_RFR = "USD-SOFR"


def validate_ore_ibor_fallback_selection(
    setup: ET.Element, input_dir: Path, asof: date, portfolio: tuple[object, ...],
) -> None:
    """Refuse an active, selected route that this pricing path ignores.

    Missing config and configured rules with no matching active vanilla swap
    are left alone. Only the USD-LIBOR-3M/USD-SOFR rule and switch date
    established by the CLI A/B evidence are in scope.
    """
    config_name = _param(setup, "iborFallbackConfig", "")
    if not config_name:
        return
    selected = {
        leg.index.strip().upper()
        for trade in portfolio if isinstance(trade, Swap)
        for leg in trade.legs
        if leg.leg_type == "float" and leg.index
    }
    if _PROVEN_ORIGIN not in selected:
        return

    config_path = _resolve(input_dir, config_name)
    try:
        root = ET.parse(config_path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError(
            f"Setup/iborFallbackConfig could not be read for selected origin {_PROVEN_ORIGIN!r}"
        ) from exc

    matching = [
        node for node in root.findall(".//Fallback")
        if (node.findtext("IborIndex") or "").strip().upper() == _PROVEN_ORIGIN
    ]
    if not matching:
        return
    if len(matching) != 1:
        raise UnsupportedInputError(
            f"Setup/iborFallbackConfig has ambiguous selected origin {_PROVEN_ORIGIN}"
        )
    node = matching[0]
    rfr = (node.findtext("RfrIndex") or "").strip().upper()
    if rfr != _PROVEN_RFR:
        raise UnsupportedInputError(
            f"Setup/iborFallbackConfig has unsupported replacement {rfr!r} "
            f"for selected origin {_PROVEN_ORIGIN}"
        )
    try:
        spread = float((node.findtext("Spread") or "").strip())
    except ValueError as exc:
        raise UnsupportedInputError(
            f"Setup/iborFallbackConfig has an invalid spread for selected origin {_PROVEN_ORIGIN}"
        ) from exc
    if not isfinite(spread):
        raise UnsupportedInputError(
            f"Setup/iborFallbackConfig has a nonfinite spread for selected origin {_PROVEN_ORIGIN}"
        )
    try:
        switch = date.fromisoformat((node.findtext("SwitchDate") or "").strip())
    except ValueError as exc:
        raise UnsupportedInputError(
            f"Setup/iborFallbackConfig has an invalid switch date for selected origin {_PROVEN_ORIGIN}"
        ) from exc
    if asof >= switch:
        raise UnsupportedInputError(
            f"Setup/iborFallbackConfig selects USD-LIBOR-3M -> USD-SOFR "
            f"(switch {switch.isoformat()}) for an active vanilla swap, but this "
            "Ingot pricing path cannot consume the fallback; request refused before publication"
        )
