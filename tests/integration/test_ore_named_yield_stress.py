"""Native ORE bf423b2 named benchmark stress for a selected swap discount curve."""
from csv import DictReader
from datetime import date
from hashlib import sha256
from math import exp
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from tests.integration.test_ore_node_stress import _stage

_EXPECTED = {
    "EUR6M": ("da38a0760db93747ab3def8cca475ac1aabdab17d1ddd16ae5ddcec917c7bae8",
              "5790fd0ef3007119ab42fb2e2b6fa1857c86091d8b6d071f983934c1997ed014",
              "5dc94206b501c3274e363fab777f159153260b7c762f2d92f9ec7dee16e29b32"),
    "EUR3M": ("93dde865c7bcb805ab3d8015ba9ab889c045d3d5484a3647803edf7ddb414027",
              "4491ff53005f403b7892fff0f9926bf57b4e53b91af9e40ab0c703edf442f767",
              "be4bfecdee0b1db6302ec9b27d432b3b5895cdebc87dc1f35c8f9d23ce4c5199"),
}
_SPREADED = {
    "EUR6M": ("cfd56d0e0d139b68931c237b3bcfc8b4d560b9211d78d9f9cc503709341ac5de",
              "8a3101108554e8c10c59eb6ec72c46589ff1d8c758b98d5235bea74469873f22"),
    "EUR3M": ("d623bf75411a98eb685cbf20830c3728761d49e5ab631790a425decafbaf006c",
              "957e37322aae1512fc86861a1c8c89fab1b2f586eea3adfba73a618601ec5eda"),
}
_FILES = ("npv.csv", "stresstest.csv", "stress_scenarios.csv")


def _named_case(tmp_path, curve, shift):
    case = _stage(tmp_path, changed=False)
    p = case / "Input"
    market = ET.parse(p / "todaysmarket.xml")
    for key, source in (("xois_eur", curve), ("default", "EUR1D")):
        group = ET.SubElement(market.getroot(), "YieldCurves", id=key)
        ET.SubElement(group, "YieldCurve", name="TERM_BENCH").text = f"Yield/EUR/{source}"
    market.write(p / "todaysmarket.xml")
    sim = ET.parse(p / "stressmarket.xml")
    item = ET.SubElement(ET.SubElement(sim.find("Market"), "BenchmarkCurves"), "BenchmarkCurve")
    ET.SubElement(item, "Name").text = "TERM_BENCH"
    ET.SubElement(item, "Currency").text = "EUR"
    tenors = ET.SubElement(sim.find("Market/YieldCurves"), "Configuration", curve="TERM_BENCH")
    ET.SubElement(tenors, "Tenors").text = "2W,6M,18M,7Y,25Y,30Y"
    sim.write(p / "stressmarket.xml")
    book = ET.parse(p / "portfolio_stress.xml")
    ET.SubElement(book.find("Trade[@id='SWAP_EUR']/Envelope/AdditionalFields"), "discount_curve").text = "TERM_BENCH"
    book.write(p / "portfolio_stress.xml")
    stress = ET.parse(p / "stresstest.xml")
    group = ET.SubElement(stress.find("StressTest[@id='combined']"), "YieldCurves")
    node = ET.SubElement(group, "YieldCurve", name="TERM_BENCH")
    for key, value in (("ShiftType", "Absolute"), ("ShiftTenors", "1Y,5Y"), ("Shifts", f"{shift},0.003")):
        ET.SubElement(node, key).text = value
    stress.write(p / "stresstest.xml")
    return case


@pytest.mark.parametrize(("curve", "shift"), [("EUR6M", "0.002"), ("EUR3M", "-0.001")])
def test_named_yield_prices_selected_role_and_refuses_decoy(tmp_path, monkeypatch, capsys, curve, shift):
    case = _named_case(tmp_path, curve, shift)
    monkeypatch.chdir(case)
    assert main(["Input/ore_stress.xml"]) == 0
    output = case / "Output/Stress"
    for name, digest in zip(_FILES, _EXPECTED[curve], strict=True):
        assert sha256((output / name).read_bytes()).hexdigest() == digest, name
    previous = {p.name: p.read_bytes() for p in output.iterdir()}
    market_path = case / "Input/todaysmarket.xml"
    market = ET.parse(market_path)
    selected = market.find("YieldCurves[@id='xois_eur']")
    selected.remove(selected.find("YieldCurve"))
    # The same alias remains in a different curve set. It must not substitute.
    market.write(market_path)
    assert main(["Input/ore_stress.xml"]) == 255
    assert "benchmark yield TERM_BENCH is absent from selected YieldCurves" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in output.iterdir()} == previous


@pytest.mark.parametrize(("curve", "shift"), [("EUR6M", "0.002"), ("EUR3M", "-0.001")])
def test_spreaded_stress_keeps_source_curves_and_writes_relative_quotes(tmp_path, monkeypatch, curve, shift):
    case = _named_case(tmp_path, curve, shift)
    path = case / "Input/stresstest.xml"
    root = ET.parse(path)
    root.find("UseSpreadedTermStructures").text = "true"
    root.write(path)
    monkeypatch.chdir(case)
    assert main(["Input/ore_stress.xml"]) == 0
    out = case / "Output/Stress"
    for name, digest in zip(_FILES, (_EXPECTED[curve][0], *_SPREADED[curve]), strict=True):
        assert sha256((out / name).read_bytes()).hexdigest() == digest, name

def _rows(path):
    with path.open() as stream:
        return list(DictReader(stream))


def test_parallel_benchmark_stress_only_moves_named_axis(tmp_path, monkeypatch):
    cases = []
    for spreaded, hashes in (
        (False, ("760576abebfe8b014832590584b7ebc7a292c7a6e8fca811798e144adfff8cfc",
                 "d194237b76357802a70beacc30b401b083f1cf71fceda163de1567362d0453d7")),
        (True, ("c6f86c464b54edb863b9212f105446608b01c1c0dd3b7cf0696b57a93e8d9d30",
                "2829c613e4e55e580f91430bdb7f01754fd40b103f5fed3639281ef5b800478c")),
    ):
        case = _named_case(tmp_path / str(spreaded), "EUR6M", "0.002")
        path = case / "Input/stresstest.xml"
        stress = ET.parse(path)
        stress.find("UseSpreadedTermStructures").text = str(spreaded).lower()
        combined = stress.find("StressTest[@id='combined']")
        for case_node in stress.getroot().findall("StressTest"):
            if case_node is not combined:
                stress.getroot().remove(case_node)
        for field in list(combined):
            if field.tag != "YieldCurves":
                combined.remove(field)
        combined.set("id", "benchmark_up")
        named = combined.find("YieldCurves/YieldCurve")
        named.find("ShiftTenors").text = "1D,35Y"
        named.find("Shifts").text = "0.01,0.01"
        stress.write(path)
        monkeypatch.chdir(case)
        assert main(["Input/ore_stress.xml"]) == 0
        out = case / "Output/Stress"
        for name, digest in zip(_FILES, (_EXPECTED["EUR6M"][0], *hashes), strict=True):
            assert sha256((out / name).read_bytes()).hexdigest() == digest, name
        base, bumped = _rows(out / "stress_scenarios.csv")
        changes = {key for key in base if key != "Scenario" and base[key] != bumped[key]}
        assert changes == {f"YieldCurve/TERM_BENCH/{i}" for i in range(6)}
        cases.append((base, bumped))
    (absolute_base, absolute), (_, relative) = cases
    asof = date(2016, 2, 5)
    dates = (date(2016, 2, 19), date(2016, 8, 5), date(2017, 8, 5),
             date(2023, 2, 5), date(2041, 2, 5), date(2046, 2, 5))
    for i, day in enumerate(dates):
        name = f"YieldCurve/TERM_BENCH/{i}"
        coefficient = float(relative[name])
        assert coefficient == pytest.approx(exp(-0.01 * (day - asof).days / 365), abs=5e-9, rel=0)
        assert float(absolute[name]) == pytest.approx(
            float(absolute_base[name]) * coefficient, abs=1e-8, rel=0)


@pytest.mark.parametrize("spreaded", [False, True])
def test_stress_cashflows_match_native_keys_and_forecasts(tmp_path, monkeypatch, capsys, spreaded):
    if spreaded:
        case = _named_case(tmp_path, "EUR6M", "0.002")
        book_path = case / "Input/portfolio_stress.xml"
        book = ET.parse(book_path)
        fx = book.find("Trade[@id='FXFWD_EURUSD_10Y']/FxForwardData")
        fx.find("BoughtAmount").text = "725000"
        fx.find("SoldAmount").text = "806000"
        book.write(book_path)
        stress_path = case / "Input/stresstest.xml"
        stress = ET.parse(stress_path)
        stress.find("UseSpreadedTermStructures").text = "true"
        stress.write(stress_path)
        stable_digest = "8da007cb409e47813a90aeb30f29eb4b3eabf45388dc35ffc523f684a9363153"
        pv_diff = -5041.7259320959
    else:
        case = _named_case(tmp_path, "EUR3M", "-0.001")
        stable_digest = "c9621862afb9f56239449f6851e5b47f2dbf7ee9591e581382b6b65fc7cd55ee"
        pv_diff = -5048.4682786577
    entry = case / "Input/ore_stress.xml"
    config = ET.parse(entry)
    config.find("Analytics/Analytic[@type='stress']/Parameter[@name='generateCashflows']").text = "Y"
    config.write(entry)
    monkeypatch.chdir(case)
    assert main(["Input/ore_stress.xml"]) == 0
    output = case / "Output/Stress"
    rows = _rows(output / "stresstest_flows.csv")
    keys = ("#TradeId", "ScenarioLabel", "LegNo", "CashflowNo", "PayDate")
    by_key = {tuple(row[name] for name in keys): row for row in rows}
    assert len(by_key) == len(rows) == 248
    columns = tuple(name for name in rows[0] if not name.startswith("PresentValue"))
    native_cells = tuple(tuple(by_key[key][column] for column in columns) for key in sorted(by_key))
    assert sha256(repr((columns, native_cells)).encode()).hexdigest() == stable_digest
    floating = by_key["SWAP_EUR", "rates", "1", "2", "2017-02-09"]
    assert floating["FlowType"] == "InterestProjected"
    assert float(floating["fixingValue_Base"]) < 0 < float(floating["fixingValue_Scen"])
    assert float(floating["PresentValue(Base)_Diff"]) == pytest.approx(pv_diff, abs=1e-8, rel=0)
    previous = {p.name: p.read_bytes() for p in output.iterdir()}
    # Native reads this control even when the standalone cashflow analytic is inactive.
    node = config.find("Analytics/Analytic[@type='cashflow']")
    ET.SubElement(node, "Parameter", name="includePastCashflows").text = "Y"
    config.write(entry)
    assert main(["Input/ore_stress.xml"]) == 255
    assert "does not support past cashflows" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in output.iterdir()} == previous
