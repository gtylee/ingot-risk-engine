"""Constrain the original equity route before any market and model work."""
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.original_cli_reports import select_original_cli_capability


@pytest.fixture
def source(tmp_path):
    raw_fixture = Path(__file__).resolve().parents[3] / "fixtures/ore_equity_mixed_xva/Input"
    shutil.copytree(raw_fixture, tmp_path / "Input")
    return tmp_path / "Input/ore.xml"


def test_supported_equity_book_routes_and_plain_equity_pricing_stays_separate(source):
    assert select_original_cli_capability(source) == "equity_mixed_xva"
    portfolio = source.parent / "portfolio.xml"
    tree = ET.parse(portfolio)
    for trade in tuple(tree.getroot()):
        if trade.findtext("TradeType") not in {"EquityForward", "EquityOption"}:
            tree.getroot().remove(trade)
    tree.write(portfolio)
    assert select_original_cli_capability(source) == "equity_mixed_xva"
    root = ET.parse(source)
    for analytic in ("simulation", "xva"):
        root.find(f"./Analytics/Analytic[@type='{analytic}']/Parameter[@name='active']").text = "N"
    root.write(source)
    assert select_original_cli_capability(source) == "equity_linear_deterministic"


@pytest.mark.parametrize("unsupported", ["Swaption", "CallableSwap", "FxOption", "CapFloor"])
def test_equity_does_not_route_a_mixed_book_with_unrepresented_families(source, unsupported):
    file = source.parent / "portfolio.xml"
    tree = ET.parse(file)
    tree.find("./Trade[@id='EUR-SWAP']/TradeType").text = unsupported
    tree.write(file)
    assert select_original_cli_capability(source) is None


@pytest.mark.parametrize("variant", ["cross_currency", "term_floating"])
def test_equity_dispatch_checks_swap_legs_not_just_trade_name(source, variant):
    file = source.parent / "portfolio.xml"
    tree = ET.parse(file)
    trade = tree.find("./Trade[@id='EUR-SWAP']")
    first, *_ = trade.findall("./SwapData/LegData")
    if variant == "cross_currency":
        first.find("Currency").text = "USD"
    else:
        first.find("LegType").text = "Floating"
        floating = ET.SubElement(first, "FloatingLegData")
        ET.SubElement(floating, "Index").text = "EUR-EURIBOR-3M"
    tree.write(file)
    assert select_original_cli_capability(source) is None


@pytest.mark.parametrize("analytic", ["simulation", "xva"])
def test_equity_xva_dispatch_requires_all_three_active_analytics(source, analytic):
    root = ET.parse(source)
    root.find(f"./Analytics/Analytic[@type='{analytic}']/Parameter[@name='active']").text = "N"
    root.write(source)
    assert select_original_cli_capability(source) is None
