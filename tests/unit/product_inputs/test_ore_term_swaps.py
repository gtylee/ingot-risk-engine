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
CONVENTIONS = ROOT / "Input/conventions.xml"
ASOF = date(2016, 2, 5)


def test_source_break_action_requires_explicit_boundary():
    # This source explicitly has mutual Break actions. MPOR checks its
    # exerciseNextBreak=N flag before passing the explicit policy.
    with pytest.raises(UnsupportedInputError, match="unsupported trade action"):
        compile_ore_term_swap_portfolio(PORTFOLIO, FIXINGS, ASOF, conventions_file=CONVENTIONS, trade_ids=("Swap_1",))
    selected = compile_ore_term_swap_portfolio(PORTFOLIO, FIXINGS, ASOF, conventions_file=CONVENTIONS,
        trade_ids=("Swap_1",), ignore_source_break_actions=True)
    assert tuple(t.trade_id for t in selected.trades) == ("Swap_1",)
    assert {flow.trade_id for flow in selected.cashflows} == {"Swap_1"}
    assert {flow.leg_no for flow in selected.cashflows} == {0, 1}
    assert dict(selected.source_sha256)["portfolioFile"] == sha256(PORTFOLIO.read_bytes()).hexdigest()
    assert dict(selected.source_sha256)["fixingDataFile"] == sha256(FIXINGS.read_bytes()).hexdigest()
    assert selected.conventions_sha256 == sha256(CONVENTIONS.read_bytes()).hexdigest()


def test_unknown_or_duplicate_selected_identity_rejects():
    for ids in (("absent",), ("Swap_1", "Swap_1"), ()):
        with pytest.raises(UnsupportedInputError, match="identities differ"):
            compile_ore_term_swap_portfolio(PORTFOLIO, FIXINGS, ASOF, conventions_file=CONVENTIONS, trade_ids=ids)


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
        compile_ore_term_swap_portfolio(target, FIXINGS, ASOF, conventions_file=CONVENTIONS, trade_ids=("Swap_1",))



@pytest.mark.parametrize("tag,index", (("IborIndex","GBP-LIBOR-6M"),("OvernightIndex","EUR-EONIA")))
def test_explicit_index_override_cannot_silently_enter_term_compiler(tmp_path, tag, index):
    root = ET.parse(CONVENTIONS).getroot()
    override = ET.SubElement(root, tag)
    ET.SubElement(override, "Id").text = index
    ET.SubElement(override, "FixingDays").text = "3"
    changed = tmp_path/"conventions.xml"
    ET.ElementTree(root).write(changed)
    with pytest.raises(UnsupportedInputError, match=f"explicit {tag} overrides"):
        compile_ore_term_swap_portfolio(PORTFOLIO, FIXINGS, ASOF,
            conventions_file=changed, trade_ids=("Swap_1",), ignore_source_break_actions=True)


@pytest.mark.parametrize("flag", ("useAtParCouponsCurves", "useAtParCouponsTrades"))
def test_mixed_source_cannot_ignore_configured_indexed_coupon_mode(tmp_path, flag):
    from types import SimpleNamespace
    from ingot.adapters.scenario_inputs.exposure_swap_portfolio import compile_exposure_swap_portfolio

    # Source-bound version of the actual mixed portfolio compiler's early
    # guard, prior to constructing contracts, marks or report rows.
    ore = tmp_path/"ore.xml"
    ore.write_text(f"<ORE><Setup><Parameter name='{flag}'>N</Parameter></Setup></ORE>")
    context = SimpleNamespace(entrypoint=ore,
        source_files={"conventionsFile":CONVENTIONS},
        source_sha256={"oreXml":sha256(ore.read_bytes()).hexdigest(),
                       "conventionsFile":sha256(CONVENTIONS.read_bytes()).hexdigest()},
        assert_sources_unchanged=lambda: None)
    with pytest.raises(UnsupportedInputError, match=flag+"=N"):
        compile_exposure_swap_portfolio(context)


def test_ibor_coupon_zero_lag_cross_calendar_fixes_preceding(tmp_path):
    root=ET.parse(PORTFOLIO).getroot()
    trade=root.find("Trade[@id='Swap_1']")
    trade.remove(trade.find("TradeActions"))
    for leg in trade.findall("SwapData/LegData"):
        for key,value in (("StartDate","20160505"),("EndDate","20220505"),("Calendar","TARGET"),("FirstDate","")):
            leg.find(f"ScheduleData/Rules/{key}").text=value
    target=tmp_path/"book.xml"
    ET.ElementTree(root).write(target)
    source=compile_ore_term_swap_portfolio(target,FIXINGS,ASOF,conventions_file=CONVENTIONS,trade_ids=("Swap_1",))
    flow=next(f for f in source.cashflows if f.index and f.accrual_start==date(2018,5,7))
    assert flow.fixing_date==date(2018,5,4)
