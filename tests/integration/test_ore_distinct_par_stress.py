"""Pinned ORE distinct discount and projected EURIBOR par stress witnesses."""
from copy import deepcopy
from csv import DictReader
from hashlib import sha256
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from tests.integration.test_ore_par_node_stress import _FILES, _stage

_VARIANTS = (
    ("marketdata_ester.csv", 275000, "1D,2Y,10Y", "0,0.003,-0.001", "1Y,5Y,10Y", "0.0015,-0.0007,0.0008"),
    ("marketdata_eur6m.csv", 213000, "1D,3Y,7Y", "0,-0.002,0.004", "18M,6Y,9Y", "-0.0012,0.0021,-0.0006"),
)
_REPORTS = (
    ("222301af524189436dac2713285a0be160cf127eb2961ab28c0972d3e957488a",
     "81737f10cbdd84bb5188c6c779c4d7d2c0819fa2bcfa7670e0d473cc0d47dead",
     "7d0dddc5c7e418ddc7fe8102c12c13ef351bac8deeccde001ccb7e078e063cd6",
     "d3400322dfc350f674a8a1f97f3d26d4eb099c86720aeb7bd17a07c453cc7da9"),
    ("537eea34a7e52fe1fb1a8392b9bd5dc798c54e8075e17a0eb1c43d64fb9efd5e",
     "e7b8ffffcb95bcc6ab085f9d964b28c12fa777e7927340a6ec0dd4a499cc51b2",
     "2794ea5f41148be18ff522c2bbd02a33cd0b29f6be99cfb9c5934efab27e5437",
     "bdcd4af50f3b418b3c22ec0a9cf0dbccb6df1651abe8f41749182b11420fcd87"),
)
_NATIVE_SHIFTS = (
    (("1D, 734D, 3654D", (0., 0.0029074611839407932, -0.0011151811962925432)),
     ("367D, 1828D, 3654D", (0.00191341, -0.00062685162384372981, 0.00095012740687532482))),
    (("1D, 1098D, 2558D", (0., -0.0019646809519939332, 0.0041953451880776651)),
     ("552D, 2193D, 3289D", (-0.00139459, 0.0020277198134689756, -0.00089222965826384157))),
)
_INDEX = "EUR-EURIBOR-3M"


def _stage_distinct(tmp_path, variant, *, cashflows=False):
    market, amount, discount_grid, discount_shift, index_grid, index_shift = _VARIANTS[variant]
    stress_path = _stage(tmp_path, amount, discount_grid, discount_shift)
    p = stress_path.parent
    entry = ET.parse(p / "ore_stress.xml")
    entry.find("Setup/Parameter[@name='marketDataFile']").text = market
    if cashflows:
        analytic = entry.find("Analytics/Analytic[@type='stress']")
        ET.SubElement(analytic, "Parameter", name="generateCashflows").text = "Y"
        ET.SubElement(analytic, "Parameter", name="scenarioCashflowOutputFile").text = "stresstest_flows.csv"
    entry.write(p / "ore_stress.xml")
    tom = ET.parse(p / "todaysmarket.xml")
    reference = tom.find("IndexForwardingCurves/Index")
    reference.set("name", _INDEX)
    reference.text = f"Yield/EUR/{_INDEX}"
    tom.write(p / "todaysmarket.xml")
    simulation = ET.parse(p / "simulation.xml")
    simulation.find("Market/Indices/Index").text = _INDEX
    simulation.write(p / "simulation.xml")
    sensitivity = ET.parse(p / "sensitivity.xml")
    curve = sensitivity.find("IndexCurves/IndexCurve")
    curve.set("index", _INDEX)
    curve.find("ShiftTenors").text = index_grid
    curve.find("ParConversion/Instruments").text = "IRS,IRS,IRS"
    curve.find("ParConversion/SingleCurve").text = "false"
    conventions = curve.find("ParConversion/Conventions")
    conventions.clear()
    ET.SubElement(conventions, "Convention", id="IRS").text = f"{_INDEX}-SWAP"
    sensitivity.write(p / "sensitivity.xml")
    stress = ET.parse(stress_path)
    curve = stress.find("StressTest/IndexCurves/IndexCurve")
    curve.set("index", _INDEX)
    curve.find("Shifts").text = index_shift
    curve.find("ShiftTenors").text = index_grid
    stress.write(stress_path)
    portfolio = ET.parse(p / "portfolio.xml")
    swap = portfolio.find("Trade/SwapData")
    floating = deepcopy(swap.find("LegData"))
    floating.find("LegType").text = "Floating"
    floating.find("Payer").text = "true"
    floating.find("DayCounter").text = "A360"
    floating.find("PaymentConvention").text = "MF"
    floating.find("ScheduleData/Rules/Tenor").text = "3M"
    floating.remove(floating.find("FixedLegData"))
    terms = ET.SubElement(floating, "FloatingLegData")
    ET.SubElement(terms, "Index").text = _INDEX
    ET.SubElement(ET.SubElement(terms, "Spreads"), "Spread").text = "0.001"
    ET.SubElement(terms, "IsInArrears").text = "false"
    ET.SubElement(terms, "FixingDays").text = "2"
    swap.append(floating)
    portfolio.write(p / "portfolio.xml")
    return stress_path


@pytest.mark.parametrize("variant", (0, 1))
def test_par_stress_distinct_discount_and_index_grids(tmp_path, variant, monkeypatch, capsys):
    stress_path = _stage_distinct(tmp_path, variant)
    monkeypatch.chdir(tmp_path)
    assert main(["Input/ore_stress.xml"]) == 0
    out = tmp_path / "Output"
    for filename, digest in zip(_FILES, _REPORTS[variant], strict=True):
        assert sha256((out / filename).read_bytes()).hexdigest() == digest, filename
    converted = ET.parse(out / "converted.xml")
    for path, (tenors, expected) in zip(
        ("StressTest/DiscountCurves/DiscountCurve", "StressTest/IndexCurves/IndexCurve"),
        _NATIVE_SHIFTS[variant], strict=True,
    ):
        curve = converted.find(path)
        assert curve.findtext("ShiftTenors") == tenors
        actual = tuple(map(float, curve.findtext("Shifts").split(",")))
        # Native XML streams the first list item with six significant digits.
        assert actual[0] == pytest.approx(expected[0], abs=5e-9, rel=0)
        assert actual[1:] == pytest.approx(expected[1:], abs=1e-15, rel=0)
    old = {p.name: p.read_bytes() for p in out.iterdir()}
    original = stress_path.read_bytes()
    stress = ET.parse(stress_path)
    stress.find(".//IndexCurve/ShiftType").text = "Relative"
    stress.write(stress_path)
    assert main(["Input/ore_stress.xml"]) == 255
    assert "absolute stress buckets" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in out.iterdir()} == old
    stress_path.write_bytes(original)
    market_path = stress_path.with_name("todaysmarket.xml")
    market = ET.parse(market_path)
    market.find("IndexForwardingCurves/Index").text = "Yield/EUR/EUR-ESTER"
    market.write(market_path)
    assert main(["Input/ore_stress.xml"]) == 255
    assert "aliased par stress requires fixed legs" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in out.iterdir()} == old


_FLOW_REPORTS = (
    ("e553767665be534c6248fe6f34ad92ecfe68c2792cb46df583d111891914e7d1",
     "0.0427602110", "-3075.370387", -129.8953060313),
    ("1f2db27f72beccedb087825ec06a4fb04bffbae5dce851c3057f2b3ca104c8b2",
     "0.0394632433", "-2202.549208", 73.6873123268),
)
_FLOW_KEY = ("#TradeId", "ScenarioLabel", "LegNo", "CashflowNo", "PayDate")


def _flow_records(path):
    with path.open() as stream:
        rows = list(DictReader(stream))
    keyed = {tuple(row[k] for k in _FLOW_KEY): row for row in rows}
    assert len(keyed) == len(rows)
    return keyed


def _stable_flow_digest(rows):
    columns = tuple(col for col in next(iter(rows.values())) if not col.startswith("PresentValue"))
    ordered = tuple(tuple(rows[key][col] for col in columns) for key in sorted(rows))
    return sha256(repr((columns, ordered)).encode()).hexdigest()


@pytest.mark.parametrize("variant", (0, 1))
def test_distinct_par_stress_writes_projected_cashflows(tmp_path, variant, monkeypatch):
    _stage_distinct(tmp_path, variant, cashflows=True)
    monkeypatch.chdir(tmp_path)
    assert main(["Input/ore_stress.xml"]) == 0
    out = tmp_path / "Output"
    for filename, digest in zip(_FILES, _REPORTS[variant], strict=True):
        assert sha256((out / filename).read_bytes()).hexdigest() == digest, filename
    rows = _flow_records(out / "stresstest_flows.csv")
    assert len(rows) == 60
    digest, fixing, amount, pv_delta = _FLOW_REPORTS[variant]
    assert _stable_flow_digest(rows) == digest
    shocked = rows["SWAP_EUR", "eur_ester_par", "1", "1", "2024-06-12"]
    assert shocked["FlowType"] == "InterestProjected"
    assert shocked["fixingValue_Base"] == "0.0408528489"
    assert shocked["fixingValue_Scen"] == fixing
    assert shocked["Amount_Scen"] == amount
    assert float(shocked["PresentValue(Base)_Diff"]) == pytest.approx(pv_delta, abs=1e-8, rel=0)


def test_distinct_par_paid_cashflows_do_not_enter_economic_valuation(tmp_path, monkeypatch, capsys):
    _stage_distinct(tmp_path, 0, cashflows=True)
    directory = tmp_path / "Input"
    portfolio_path = directory / "portfolio.xml"
    portfolio = ET.parse(portfolio_path)
    for start in portfolio.findall("Trade/SwapData/LegData/ScheduleData/Rules/StartDate"):
        start.text = "20221205"
    portfolio.write(portfolio_path)
    fixing_path = directory / "fixings.csv"
    original = fixing_path.read_text().rstrip() + "\n"
    observed = [
        "2022-12-01,EUR-EURIBOR-3M,0.031000",
        "2023-03-02,EUR-EURIBOR-3M,0.032000",
        "2023-06-01,EUR-EURIBOR-3M,0.033000",
        "2023-09-01,EUR-EURIBOR-3M,0.034000",
        "2023-12-01,EUR-EURIBOR-3M,0.035000",
    ]
    fixing_path.write_text(original + "\n".join(observed) + "\n")

    monkeypatch.chdir(tmp_path)
    assert main(["Input/ore_stress.xml"]) == 0
    out = tmp_path / "Output"
    flow_path = out / "stresstest_flows.csv"
    live = _flow_records(flow_path)
    assert len(live) == 62
    assert _stable_flow_digest(live) == "fb402536d8f32332b67f2400ed67bfd49915dec21dc2327a86ae6d40ad249b3d"
    priced = {name: (out / name).read_bytes() for name in (*_FILES, "converted.xml")}
    assert sha256(priced["npv.csv"]).hexdigest() == "2f2f719baf86cf1fa6ed4685a35f1e345a2869a5a7e478647b10225e8e047ff5"
    assert sha256(priced["stresstest.csv"]).hexdigest() == "c055a7d07fecafecd7947ec14351f3380349c627d41bcea79c16639a1cbbf30b"
    entry_path = directory / "ore_stress.xml"
    entry = ET.parse(entry_path)
    analytic = ET.SubElement(entry.find("Analytics"), "Analytic", type="cashflow")
    ET.SubElement(analytic, "Parameter", name="active").text = "N"
    ET.SubElement(analytic, "Parameter", name="includePastCashflows").text = "Y"
    entry.write(entry_path)
    assert main(["Input/ore_stress.xml"]) == 0
    assert all((out / name).read_bytes() == report for name, report in priced.items())
    paid = _flow_records(flow_path)
    assert {key: paid[key] for key in live} == live
    assert len(paid) == 74
    assert _stable_flow_digest(paid) == "37c9372a2d519c5fdec565777fef104b6adbf64d3caae51f817791fc3f258dd4"
    same_day = paid["SWAP_EUR", "eur_ester_par", "1", "5", "2024-03-05"]
    assert same_day["Amount_Base"] == same_day["Amount_Scen"] == "-2502.500000"
    assert same_day["PresentValue(Base)_Diff"] == "0.0000000000"

    previous = {p.name: p.read_bytes() for p in out.iterdir()}
    fixing_path.write_text(original + "\n".join(observed[1:]) + "\n")
    assert main(["Input/ore_stress.xml"]) == 255
    assert "historical par stress cashflows require observed paid fixings" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous
