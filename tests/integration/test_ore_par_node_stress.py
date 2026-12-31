"""Pinned ORE bf423b2, priced fixed cashflows with native par conversion."""
from hashlib import sha256
from json import loads
from pathlib import Path
from shutil import copytree
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main

_SOURCE = Path(__file__).resolve().parents[1] / "fixtures/par_stress_conversion_source/Input/ParStress"
_FILES = ("npv.csv", "stresstest.csv", "stress_scenarios.csv", "stress_scenario_par_rates.csv")
_EXPECTED = {
    "base": (
        "d3587690d8d870a5f9c86794df9b2ac0583108a1964514b5298774b07458788d",
        "a4f19d411c76c3a4f4493cb41802208a8fefae16ffdd82125421003254fa2869",
        "3bbad737dcc0f894c88e505164d65c0c61eec8dc20b8277b3e3fc4dd94da0499",
        "eb3896ca74fc88696ae201e9371f1d6e3ba29f8e06268796a022662ab737c17c",
    ),
    "changed": (
        "3e7f3cca563bda9808138bacc68f5239e5f94a63cb6dbd77e24dfc64ebb0769e",
        "acbbd59bdf46fed73125b1ff418bb86a6fb064fc269466c41f216993cfce4071",
        "61e783aa972eec2e547323ca655f460f27c4883099ab5ffce32e4d85295813f4",
        "046e7cf9756968d5b3e7a24513ad5272bbe674c7e288bf2a58019f1b6ba482a9",
    ),
}


def _stage(tmp_path, amount, tenors, shifts):
    input_dir = tmp_path / "Input"
    copytree(_SOURCE, input_dir)
    (input_dir / "ore_stress.xml").write_text("""<ORE>
  <Setup>
    <Parameter name="asofDate">2024-03-05</Parameter>
    <Parameter name="inputPath">Input</Parameter>
    <Parameter name="outputPath">Output</Parameter>
    <Parameter name="logFile">log.txt</Parameter>
    <Parameter name="marketDataFile">marketdata_ester.csv</Parameter>
    <Parameter name="fixingDataFile">fixings.csv</Parameter>
    <Parameter name="implyTodaysFixings">N</Parameter>
    <Parameter name="curveConfigFile">curveconfig.xml</Parameter>
    <Parameter name="conventionsFile">conventions.xml</Parameter>
    <Parameter name="marketConfigFile">todaysmarket.xml</Parameter>
    <Parameter name="pricingEnginesFile">pricingengine.xml</Parameter>
    <Parameter name="portfolioFile">portfolio.xml</Parameter>
    <Parameter name="observationModel">None</Parameter>
  </Setup>
  <Markets>
    <Parameter name="pricing">default</Parameter>
    <Parameter name="simulation">default</Parameter>
  </Markets>
  <Analytics>
    <Analytic type="npv">
      <Parameter name="active">Y</Parameter>
      <Parameter name="baseCurrency">EUR</Parameter>
      <Parameter name="outputFileName">npv.csv</Parameter>
    </Analytic>
    <Analytic type="curves">
      <Parameter name="active">N</Parameter>
      <Parameter name="outputTodaysMarketCalibration">N</Parameter>
    </Analytic>
    <Analytic type="stress">
      <Parameter name="active">Y</Parameter>
      <Parameter name="precision">6</Parameter>
      <Parameter name="marketConfigFile">simulation.xml</Parameter>
      <Parameter name="stressConfigFile">parstresstest.xml</Parameter>
      <Parameter name="sensitivityConfigFile">sensitivity.xml</Parameter>
      <Parameter name="stressZeroScenarioDataFile">converted.xml</Parameter>
      <Parameter name="scenarioOutputFile">stresstest.csv</Parameter>
      <Parameter name="outputThreshold">0</Parameter>
    </Analytic>
  </Analytics>
</ORE>""")
    (input_dir / "portfolio.xml").write_text(f"""<Portfolio>
  <Trade id="SWAP_EUR">
    <TradeType>Swap</TradeType>
    <Envelope><CounterParty>CPTY_A</CounterParty><NettingSetId>CPTY_A</NettingSetId></Envelope>
    <SwapData><LegData>
      <LegType>Fixed</LegType><Payer>false</Payer><Currency>EUR</Currency>
      <Notionals><Notional>{amount}</Notional></Notionals>
      <DayCounter>30/360</DayCounter><PaymentConvention>F</PaymentConvention>
      <FixedLegData><Rates><Rate>0.011244</Rate></Rates></FixedLegData>
      <ScheduleData><Rules>
        <StartDate>20240312</StartDate><EndDate>20300215</EndDate><Tenor>1Y</Tenor>
        <Calendar>TARGET</Calendar><Convention>MF</Convention><TermConvention>MF</TermConvention>
        <Rule>Forward</Rule>
      </Rules></ScheduleData>
    </LegData></SwapData>
  </Trade>
</Portfolio>""")
    market_path = input_dir / "todaysmarket.xml"
    market = ET.parse(market_path)
    keep = {"Configuration": None, "DiscountingCurves": ("currency", "EUR"),
            "IndexForwardingCurves": ("name", "EUR-ESTER")}
    for group in list(market.getroot()):
        if group.tag not in keep or group.get("id") != "default":
            market.getroot().remove(group)
        elif keep[group.tag]:
            attr, value = keep[group.tag]
            for child in list(group):
                if child.get(attr) != value:
                    group.remove(child)
    market.write(market_path)
    sensitivity_path = input_dir / "sensitivity.xml"
    sensitivity = ET.parse(sensitivity_path)
    axes = sensitivity.findall(".//DiscountCurve") + sensitivity.findall(".//IndexCurve")
    for axis in axes:
        axis.find("ShiftTenors").text = tenors
        axis.find("ParConversion/Instruments").text = "DEP,OIS,OIS"
    sensitivity.write(sensitivity_path)
    stress_path = input_dir / "parstresstest.xml"
    stress = ET.parse(stress_path)
    case = stress.find("StressTest")
    for group in list(case):
        if not len(group):
            case.remove(group)
    for axis in case.findall(".//DiscountCurve") + case.findall(".//IndexCurve"):
        axis.find("ShiftTenors").text = tenors
        axis.find("Shifts").text = shifts
    stress.write(stress_path)
    return stress_path


@pytest.mark.parametrize(("name", "amount", "tenors", "shifts", "days", "zero"), [
    ("base", 275000, "1D,2Y,10Y", "0,0.003,-0.001", "1D, 734D, 3654D",
     (0.0, 0.0029074611839407932, -0.0011151811962925432)),
    ("changed", 213000, "1D,3Y,7Y", "0,-0.002,0.004", "1D, 1098D, 2558D",
     (0.0, -0.0019454677701063671, 0.0042502879968567631)),
])
def test_stress_prices_native_par_targets_on_aligned_dates(
        tmp_path, monkeypatch, capsys, name, amount, tenors, shifts, days, zero):
    stress_path = _stage(tmp_path, amount, tenors, shifts)
    monkeypatch.chdir(tmp_path)
    assert main(["Input/ore_stress.xml"]) == 0
    out = tmp_path / "Output"
    for filename, digest in zip(_FILES, _EXPECTED[name], strict=True):
        assert sha256((out / filename).read_bytes()).hexdigest() == digest, filename
    manifest = loads((out / "ingot_original_report_manifest.json").read_text())
    assert manifest["complete"]
    assert set(manifest["computed_report_files"]) == {*_FILES, "converted.xml"}
    converted = ET.parse(out / "converted.xml")
    assert converted.findtext("StressTest/ParShifts/IRCurves") == "false"
    for family, item in (("DiscountCurves", "DiscountCurve"), ("IndexCurves", "IndexCurve")):
        axis = converted.find(f"StressTest/{family}/{item}")
        assert axis.findtext("ShiftTenors") == days
        assert tuple(map(float, axis.findtext("Shifts").split(","))) == pytest.approx(zero, abs=1e-15, rel=0)
    previous = {p.name: p.read_bytes() for p in out.iterdir()}
    stress = ET.parse(stress_path)
    stress.find(".//IndexCurve/Shifts").text = "0,0.001,0"
    stress.write(stress_path)
    assert main(["Input/ore_stress.xml"]) == 255
    assert "absolute stress buckets must align and agree" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous
