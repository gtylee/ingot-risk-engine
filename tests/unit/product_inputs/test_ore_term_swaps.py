"""Selected fixed/Ibor source swap compilation without invented exchanges."""
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.product_inputs.ore_term_swaps import compile_ore_term_swap_portfolio
from ingot.errors import UnsupportedInputError


ROOT = Path(__file__).resolve().parents[2] / "fixtures/ore_mpor_predecessor/Examples"
PORTFOLIO = ROOT / "ExposureWithCollateral/Input/portfolio.xml"
FIXINGS = ROOT / "Input/fixings_20160205.txt"
ASOF = date(2016, 2, 5)


def test_source_break_action_requires_explicit_boundary():
    # This source explicitly has mutual Break actions. MPOR checks its
    # exerciseNextBreak=N flag before passing the explicit policy.
    with pytest.raises(UnsupportedInputError, match="unsupported trade action"):
        compile_ore_term_swap_portfolio(PORTFOLIO, FIXINGS, ASOF, trade_ids=("Swap_1",))
    selected = compile_ore_term_swap_portfolio(PORTFOLIO, FIXINGS, ASOF,
        trade_ids=("Swap_1",), ignore_source_break_actions=True)
    assert tuple(t.trade_id for t in selected.trades) == ("Swap_1",)
    assert {flow.trade_id for flow in selected.cashflows} == {"Swap_1"}
    assert {flow.leg_no for flow in selected.cashflows} == {0, 1}
    assert dict(selected.source_sha256)["portfolioFile"] == sha256(PORTFOLIO.read_bytes()).hexdigest()
    assert dict(selected.source_sha256)["fixingDataFile"] == sha256(FIXINGS.read_bytes()).hexdigest()


def test_unknown_or_duplicate_selected_identity_rejects():
    for ids in (("absent",), ("Swap_1", "Swap_1"), ()):
        with pytest.raises(UnsupportedInputError, match="identities differ"):
            compile_ore_term_swap_portfolio(PORTFOLIO, FIXINGS, ASOF, trade_ids=ids)


def test_selected_local_terms_reject_principal_exchange(tmp_path):
    root = ET.parse(PORTFOLIO).getroot()
    selected = root.find("Trade[@id='Swap_1']")
    selected.remove(selected.find("TradeActions"))
    notionals = selected.find("SwapData/LegData/Notionals")
    exchanges = ET.SubElement(notionals, "Exchanges")
    ET.SubElement(exchanges, "NotionalInitialExchange").text = "true"
    target = tmp_path / "portfolio.xml"
    ET.ElementTree(root).write(target)
    with pytest.raises(UnsupportedInputError, match="NotionalInitialExchange"):
        compile_ore_term_swap_portfolio(target, FIXINGS, ASOF, trade_ids=("Swap_1",))
