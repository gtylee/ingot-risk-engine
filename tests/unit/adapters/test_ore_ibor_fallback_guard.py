from datetime import date
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_ibor_fallback_guard import validate_ore_ibor_fallback_selection
from ingot.domain import Swap, SwapLeg
from ingot.errors import UnsupportedInputError


def _swap(index: str = "USD-LIBOR-3M") -> Swap:
    leg = SwapLeg(
        payer=False, currency="USD", notional=1_000_000, leg_type="float",
        start=date(2024, 1, 3), end=date(2026, 1, 3), tenor="3M",
        calendar="US", convention="MF", term_convention="MF",
        day_count="A360", index=index,
    )
    return Swap("trade", "cpty", "netting", (leg,))


def _request(tmp_path: Path, switch: str = "2023-07-01", *, origin: str = "USD-LIBOR-3M",
             rfr: str = "USD-SOFR", spread: str = "0.0026161", configured: bool = True):
    setup = ET.fromstring("<Setup/>")
    if configured:
        (tmp_path / "fallback.xml").write_text(
            f"<IborFallbackConfig><Fallback><IborIndex>{origin}</IborIndex>"
            f"<RfrIndex>{rfr}</RfrIndex><Spread>{spread}</Spread>"
            f"<SwitchDate>{switch}</SwitchDate></Fallback></IborFallbackConfig>")
        ET.SubElement(setup, "Parameter", name="iborFallbackConfig").text = "fallback.xml"
    return setup


def test_selected_pair_uses_configured_switch_date(tmp_path):
    setup = _request(tmp_path, "2023-07-10")
    portfolio = (_swap(),)

    validate_ore_ibor_fallback_selection(setup, tmp_path, date(2023, 7, 9), portfolio)
    with pytest.raises(UnsupportedInputError, match="switch 2023-07-10"):
        validate_ore_ibor_fallback_selection(setup, tmp_path, date(2023, 7, 10), portfolio)


@pytest.mark.parametrize(("switch", "spread", "rfr"), [
    ("not-a-date", "0.0026", "USD-SOFR"),
    ("2023-07-01", "nan", "USD-SOFR"),
    ("2023-07-01", "0.0026", "USD-OTHER"),
])
def test_invalid_selected_rule_fails_closed(tmp_path, switch, spread, rfr):
    setup = _request(tmp_path, switch, spread=spread, rfr=rfr)
    with pytest.raises(UnsupportedInputError, match="Setup/iborFallbackConfig"):
        validate_ore_ibor_fallback_selection(setup, tmp_path, date(2023, 7, 20), (_swap(),))


def test_unrelated_or_absent_configuration_remains_dormant(tmp_path):
    unrelated = _request(tmp_path, origin="USD-LIBOR-1M")
    validate_ore_ibor_fallback_selection(unrelated, tmp_path, date(2025, 1, 1), (_swap(),))

    absent = _request(tmp_path, configured=False)
    validate_ore_ibor_fallback_selection(absent, tmp_path, date(2025, 1, 1), (_swap(),))


def test_non_selected_configured_origin_remains_dormant(tmp_path):
    setup = _request(tmp_path)
    validate_ore_ibor_fallback_selection(setup, tmp_path, date(2025, 1, 1), (_swap("USD-SOFR"),))
