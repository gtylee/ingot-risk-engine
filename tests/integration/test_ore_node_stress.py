"""Mixed swap/FX forward stress witnesses recorded on pinned native ORE.

Native executable SHA-256 4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4.
The nine staged public files match bf423b2bfe863914618ff8062a28c58038a0d0ab.
The hashes cover all 840 printed market coordinates and all eight trade/scenario rows.
"""
import csv
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES

_EXPECTED = {
    False: {
        "npv.csv": "10816b2e97ecf5abfd43a1ffe5e3b3e7ec634dd6af82334ac206f802ba4a9c3e",
        "stress_scenarios.csv": "1d5187d336ec8851e51b8edbf0da2ce2771868820776cd661acbdb2765c44e86",
        "stresstest.csv": "d4b0ad3c05ce0f3cb07c659a890138fbd7cfdf30b0a393613262f5311078d350",
    },
    True: {
        "npv.csv": "10816b2e97ecf5abfd43a1ffe5e3b3e7ec634dd6af82334ac206f802ba4a9c3e",
        "stress_scenarios.csv": "e845df5b4b597eb1f99adb7c79c28cba21a9cdfeb5fe6d1d69cd3b76af7a576d",
        "stresstest.csv": "9395254d28c767b76aa1c785fc9a888760592ae443ab812b5c58bf3ca9a88943",
    },
}


def _stage(root: Path, *, changed: bool) -> Path:
    if not NATIVE_EXAMPLES.is_dir():
        pytest.skip("stage pinned public ORE inputs with scripts/stage_test_sources.py")
    for folder, names in (
        ("Input", ("market_20160205.txt", "fixings_20160205.txt", "curveconfig.xml")),
        ("MarketRisk/Input", ("ore_stress.xml", "stressmarket.xml", "conventions.xml",
                              "todaysmarket.xml", "pricingengine.xml", "portfolio_stress.xml")),
    ):
        inputs = root / folder
        inputs.mkdir(parents=True)
        for name in names:
            copyfile(NATIVE_EXAMPLES / folder / name, inputs / name)
    inputs = root / "MarketRisk/Input"
    portfolio = ET.parse(inputs / "portfolio_stress.xml")
    for trade in list(portfolio.getroot()):
        if trade.get("id") not in {"SWAP_EUR", "FXFWD_EURUSD_10Y"}:
            portfolio.getroot().remove(trade)
    portfolio.write(inputs / "portfolio_stress.xml")

    run = ET.parse(inputs / "ore_stress.xml")
    for analytic in ("cashflow", "curves"):
        run.find(f"./Analytics/Analytic[@type='{analytic}']/Parameter[@name='active']").text = "N"
    ET.SubElement(run.find("./Analytics/Analytic[@type='curves']"), "Parameter",
                  name="outputTodaysMarketCalibration").text = "N"
    stress = run.find("./Analytics/Analytic[@type='stress']")
    stress.find("Parameter[@name='generateCashflows']").text = "N"
    stress.find("Parameter[@name='outputThreshold']").text = "0"
    run.write(inputs / "ore_stress.xml")

    config = ET.parse(inputs / "stressmarket.xml")
    market = config.find("Market")
    for node in list(market):
        if node.tag not in {"BaseCurrency", "Currencies", "YieldCurves", "Indices"}:
            market.remove(node)
    config.write(inputs / "stressmarket.xml")

    d_tenors, d_sizes = ("6M,18M,7Y", "-0.0004,0.0013,0.0007") if changed else ("2W,30Y", "0.001,0.001")
    i_tenors, i_sizes = ("1Y,18M,8Y", "0.02,-0.013,0.033") if changed else (d_tenors, d_sizes)
    rates = (
        '<DiscountCurves><DiscountCurve ccy="EUR"><ShiftType>Absolute</ShiftType>'
        f'<Shifts>{d_sizes}</Shifts><ShiftTenors>{d_tenors}</ShiftTenors></DiscountCurve></DiscountCurves>'
        '<IndexCurves><IndexCurve index="EUR-EURIBOR-6M">'
        f'<ShiftType>{"Relative" if changed else "Absolute"}</ShiftType>'
        f'<Shifts>{i_sizes}</Shifts><ShiftTenors>{i_tenors}</ShiftTenors></IndexCurve></IndexCurves>'
    )
    fx = ('<FxSpots><FxSpot ccypair="USDEUR">'
          f'<ShiftType>{"Absolute" if changed else "Relative"}</ShiftType>'
          f'<ShiftSize>{"-0.017" if changed else "0.01"}</ShiftSize></FxSpot></FxSpots>')
    cases = (("rates", rates), ("fx", fx), ("combined", rates + fx))
    (inputs / "stresstest.xml").write_text(
        '<StressTesting><UseSpreadedTermStructures>false</UseSpreadedTermStructures>'
        + ''.join(f'<StressTest id="{label}">{shocks}</StressTest>' for label, shocks in cases)
        + '</StressTesting>\n')
    return inputs.parent


@pytest.mark.parametrize("changed", (False, True), ids=("parallel", "off-grid-relative"))
def test_native_node_stress_report_hashes_and_failed_generation(tmp_path, monkeypatch, capsys, changed):
    case = _stage(tmp_path, changed=changed)
    monkeypatch.chdir(case)
    assert main(["Input/ore_stress.xml"]) == 0
    output = case / "Output/Stress"
    for name, digest in _EXPECTED[changed].items():
        assert sha256((output / name).read_bytes()).hexdigest() == digest, name
    with (output / "stress_scenarios.csv").open() as stream:
        scenarios = list(csv.DictReader(stream))
    assert len(scenarios) == 4 and all(len(row) == 213 for row in scenarios)
    with (output / "stresstest.csv").open() as stream:
        trade_scenarios = list(csv.DictReader(stream))
    assert len({(row["#TradeId"], row["ScenarioLabel"]) for row in trade_scenarios}) == 8
    assert trade_scenarios[0]["Base NPV"] == "179361.405574"
    assert "179397.791901" in (output / "npv.csv").read_text()

    # A native FX cross is not an independently shifted spot on this grid.
    previous = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    config = case / "Input/stresstest.xml"
    config.write_text(config.read_text().replace('ccypair="USDEUR"', 'ccypair="USDGBP"'))
    assert main(["Input/ore_stress.xml"]) == 255
    assert "absent from the native-oriented FX grid" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous
