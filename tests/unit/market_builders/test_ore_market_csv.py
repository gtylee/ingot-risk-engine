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


def test_request_quote_records_reselect_and_recheck_contents(tmp_path, monkeypatch):
    import os
    from ingot.adapters.market_inputs import ore_market_csv as csv

    path = tmp_path / "market.csv"
    text = "20160205 A 1\n20160205 A 2\n20160206 A 3\n20160205 B 4\n"
    path.write_text(text)
    stat = path.stat()
    parses = []
    original = csv._ore_quote_records

    def count(source, raw):
        parses.append(raw)
        yield from original(source, raw)

    monkeypatch.setattr(csv, "_ore_quote_records", count)
    asof = date(2016, 2, 5)
    with pytest.raises(ValueError, match="expects 3 fields"), csv.reuse_quote_records():
        first, duplicates = read_ore_market_quotes(path, asof, {"A"})
        first["A"] = -1
        assert duplicates[0].kept_value == 1 and duplicates[0].skipped_value == 2
        assert read_ore_market_quotes(path, asof, {"A", "B"})[0] == {"A": 1, "B": 4}
        assert read_ore_market_quotes(path, date(2016, 2, 6), {"A"}) == ({"A": 3}, ())
        assert len(parses) == 1
        path.write_text(text.replace("A 1", "A 9"))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert path.stat().st_size == stat.st_size
        assert read_ore_market_quotes(path, asof, {"A"})[0] == {"A": 9}
        assert len(parses) == 2
        path.write_text(text + "invalid\n")
        read_ore_market_quotes(path, asof, {"A"})
    assert csv._bound_records.get() is None
    path.write_text(text)
    assert read_ore_market_quotes(path, asof, {"A"})[0] == {"A": 1}
    assert len(parses) == 4


def test_helper_and_loader_keep_distinct_grammars_and_recheck_bytes(tmp_path, monkeypatch):
    import os
    from ingot.adapters.market_inputs import ore_market_csv as csv

    path = tmp_path / "market.csv"
    raw = b"20160205 A 1 # inline\nbad-date unused unpriced\n"
    path.write_bytes(raw)
    stat = path.stat()
    calls = []
    parser = csv._helper_fields

    def count(source, text):
        calls.append(text)
        yield from parser(source, text)

    monkeypatch.setattr(csv, "_helper_fields", count)
    with pytest.raises(ValueError, match="expects 3 fields"), csv.reuse_quote_records():
        for _ in range(2):
            assert tuple(csv.helper_quote_fields(path, path.read_bytes())) == (
                ("20160205", "A", "1"), ("bad-date", "unused", "unpriced"))
        assert len(calls) == 1
        path.write_bytes(raw.replace(b"A 1", b"A 9"))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert tuple(csv.helper_quote_fields(path, path.read_bytes()))[0][-1] == "9"
        assert len(calls) == 2
        read_ore_market_quotes(path, date(2016, 2, 5), {"A"})
    assert csv._bound_records.get() is None
