from datetime import date

import pytest

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _market_quotes
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes


def test_selected_quotes_follow_ore_loader_separators_and_first_duplicate(tmp_path):
    source = tmp_path / "market.csv"
    source.write_text(
        "# comment\n"
        "2016-02-05,FX/RATE/EUR/USD,1.03181717\n"
        "20160205;FX/RATE/EUR/USD;1.02615295\n"
        "20160205\tIR_SWAP/RATE/EUR/1D/6M\t0.001\n"
        "20160205   ZERO/RATE/EUR/EUR1D/A360/1Y   0.002\n",
        encoding="utf-8")

    values, duplicates = read_ore_market_quotes(source, date(2016, 2, 5),
        {"FX/RATE/EUR/USD", "IR_SWAP/RATE/EUR/1D/6M", "ZERO/RATE/EUR/EUR1D/A360/1Y"})
    assert values["FX/RATE/EUR/USD"] == pytest.approx(1.03181717)
    assert values["IR_SWAP/RATE/EUR/1D/6M"] == pytest.approx(0.001)
    assert values["ZERO/RATE/EUR/EUR1D/A360/1Y"] == pytest.approx(0.002)
    assert len(duplicates) == 1
    assert (duplicates[0].kept_line, duplicates[0].skipped_line) == (2, 3)
    assert (duplicates[0].kept_value, duplicates[0].skipped_value) == pytest.approx(
        (1.03181717, 1.02615295))


def test_market_quote_warning_retains_source_lines_and_winning_value(tmp_path):
    source = tmp_path / "market.csv"
    source.write_text("20160205,FX/RATE/EUR/USD,1.03181717\n"
                      "20160205,FX/RATE/EUR/USD,1.02615295\n", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match=r"kept FX/RATE/EUR/USD=1.03181717.*market.csv:1.*skipped duplicate 1.02615295.*market.csv:2"):
        values = _market_quotes(source, date(2016, 2, 5), {"FX/RATE/EUR/USD"})
    assert values["FX/RATE/EUR/USD"] == pytest.approx(1.03181717)
