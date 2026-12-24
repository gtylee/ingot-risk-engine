from __future__ import annotations

from datetime import date
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.ore_par_stress_conversion_private import (
    bind_private_par_stress_conversion_request,
    stage_private_par_stress_conversion,
)
from ingot.adapters.risk_inputs.ore_par_stress_inverse_private import PrivateParStressInversionError
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars
from ingot.adapters.risk_inputs.ore_zero_to_par_private import SpreadedParCurveRole
from ingot.errors import UnsupportedInputError
from ingot.market_types import MarketSnapshot, ResolvedMarketRole, ResolvedObjectMapping, SelectedCurveSpec
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument
from tests.unit.adapters.risk_inputs.test_ore_zero_to_par_private import _private_case
from xml.etree import ElementTree as ET


TENORS = "1Y,2Y,3Y"
SENS = f"""<SensitivityAnalysis><DiscountCurves><DiscountCurve ccy="EUR">
<ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
<ShiftTenors>{TENORS}</ShiftTenors><ParConversion><Instruments>OIS,OIS,OIS</Instruments>
<SingleCurve>true</SingleCurve><Conventions><Convention id="OIS">EurOis</Convention></Conventions>
</ParConversion></DiscountCurve></DiscountCurves><IndexCurves><IndexCurve index="EUR-ESTER">
<ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
<ShiftTenors>{TENORS}</ShiftTenors><ParConversion><Instruments>OIS,OIS,OIS</Instruments>
<SingleCurve>true</SingleCurve><Conventions><Convention id="OIS">EurOis</Convention></Conventions>
</ParConversion></IndexCurve></IndexCurves><UseSpreadedTermStructures>true</UseSpreadedTermStructures>
</SensitivityAnalysis>"""
STRESS = f"""<StressTesting><UseSpreadedTermStructures>true</UseSpreadedTermStructures><StressTest id="base-up">
<ParShifts><IRCurves>true</IRCurves><SurvivalProbability>false</SurvivalProbability>
<CapFloorVolatilities>false</CapFloorVolatilities></ParShifts>
<DiscountCurves><DiscountCurve ccy="EUR"><ShiftType>Absolute</ShiftType>
<Shifts>0,0.001,0</Shifts><ShiftTenors>{TENORS}</ShiftTenors></DiscountCurve></DiscountCurves>
<IndexCurves><IndexCurve index="EUR-ESTER"><ShiftType>Absolute</ShiftType>
<Shifts>0,0.001,0</Shifts><ShiftTenors>{TENORS}</ShiftTenors></IndexCurve></IndexCurves>
</StressTest></StressTesting>"""


def _market() -> MarketSnapshot:
    spec = SelectedCurveSpec("EUR-ESTER", "EUR", "zero_rate", "LogLinear", "Actual/365 (Fixed)",
                             True, "FlatZero", ())
    role = ResolvedMarketRole("simulation", "default", "default", {
        "DiscountingCurves": ResolvedObjectMapping("DiscountingCurves", "default",
                                                   {"EUR": "Yield/EUR/EUR-ESTER"}, {"EUR": "default"}),
        "IndexForwardingCurves": ResolvedObjectMapping("IndexForwardingCurves", "default",
                                                        {"EUR-ESTER": "Yield/EUR/EUR-ESTER"},
                                                        {"EUR-ESTER": "default"}),
    })
    return MarketSnapshot(date(2024, 3, 5), "EUR", {}, {}, {"EUR": "EUR-ESTER"},
                          {"EUR-ESTER": "EUR-ESTER"}, {}, selected_market_role=role,
                          curve_specs={"EUR-ESTER": spec},
                          source_sha256={"market_config": "a" * 64, "curve_config": "b" * 64})


def _source_case(tmp_path: Path, *, stress: str = STRESS, sensitivity: str = SENS,
                 other_active: bool = False, portfolio: str = "<Portfolio><Trade id='live'/><Trade id='matured'/></Portfolio>") -> Path:
    inp = tmp_path / "Input"
    inp.mkdir(parents=True)
    (inp / "simulation.xml").write_text("<Simulation><Market/></Simulation>")
    (inp / "stress.xml").write_text(stress)
    (inp / "sensitivity.xml").write_text(sensitivity)
    (inp / "pricing.xml").write_text("<PricingEngines/>")
    (inp / "conventions.xml").write_text("<Conventions/>")
    (inp / "curveconfig.xml").write_text("<CurveConfiguration/>")
    (inp / "marketdata.csv").write_text("date,quote\n2024-03-05,0.03\n")
    (inp / "fixings.csv").write_text("date,index,value\n")
    (inp / "portfolio.xml").write_text(portfolio)
    second = '<Analytic type="curves"><Parameter name="active">Y</Parameter></Analytic>' if other_active else ""
    ore = tmp_path / "ore.xml"
    ore.write_text(f"""<ORE><Setup><Parameter name="inputPath">Input</Parameter>
<Parameter name="marketDataFile">marketdata.csv</Parameter><Parameter name="fixingDataFile">fixings.csv</Parameter>
<Parameter name="curveConfigFile">curveconfig.xml</Parameter><Parameter name="conventionsFile">conventions.xml</Parameter>
<Parameter name="portfolioFile">portfolio.xml</Parameter><Parameter name="pricingEnginesFile">pricing.xml</Parameter>
</Setup><Analytics><Analytic type="parStressConversion"><Parameter name="active">Y</Parameter>
<Parameter name="marketConfigFile">simulation.xml</Parameter><Parameter name="stressConfigFile">stress.xml</Parameter>
<Parameter name="sensitivityConfigFile">sensitivity.xml</Parameter><Parameter name="pricingEnginesFile">pricing.xml</Parameter>
<Parameter name="stressZeroScenarioDataFile">converted.xml</Parameter></Analytic>{second}</Analytics></ORE>""")
    return ore


def test_binds_source_owned_conversion_case_and_preserves_full_portfolio_manifest(tmp_path):
    ore = _source_case(tmp_path)
    request = bind_private_par_stress_conversion_request(ore, _market())
    assert request.scenario_label == "base-up"
    assert request.discount_qualifier == "EUR"
    assert request.index_qualifier == "EUR-ESTER"
    assert len(request.helper_keys) == len(request.index_helper_keys) == 3
    assert len(request.target_par_shifts) == 6
    assert request.target_par_shifts[request.helper_keys[1]] == pytest.approx(0.001)
    assert request.output_filename == "converted.xml"
    assert "setup:portfolioFile" in request.source_paths
    assert request.source_sha256["setup:portfolioFile"] == sha256(
        request.source_paths["setup:portfolioFile"].read_bytes()).hexdigest()
    request.verify_source_files()


def test_private_conversion_stages_both_alias_axes_without_publication(tmp_path):
    request = bind_private_par_stress_conversion_request(_source_case(tmp_path), _market())
    index_specs, base, roles = _private_case((0.0, 0.0, 0.0))
    discount_specs = tuple(RateParInstrument(
        RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": tenor}), tenor,
        "OIS", "EUR-ESTER-OIS", "EUR", "EUR-ESTER", True,
    ) for tenor in ("1Y", "2Y", "3Y"))
    specs = (*discount_specs, *index_specs)
    _, pillars = par_quotes_and_pillars(specs, base, at_par=True)
    asof = ql.Date(base.asof.day, base.asof.month, base.asof.year)
    source = base.discount_curves["EUR"]
    shift_times = tuple(float(source.dayCounter().yearFraction(asof, pillars[item.key]))
                        for item in discount_specs)
    aligned = replace(roles[0].state, shift_times=shift_times)
    roles = (SpreadedParCurveRole("discount", "EUR", aligned, roles[0].query_dates),
             SpreadedParCurveRole("forward", "EUR-ESTER", aligned, roles[1].query_dates))
    stage, inverse = stage_private_par_stress_conversion(
        request, specs, base, roles, at_par=True, lower_bound=-0.05, upper_bound=0.10)
    assert stage.scenario_label == "base-up"
    assert stage.output_filename == "converted.xml"
    assert len(stage.zero_shifts) == len(stage.recomputed_par_quotes) == 6
    assert abs(stage.zero_shifts[discount_specs[1].key]) > 1e-4
    assert stage.zero_shifts[index_specs[1].key] == pytest.approx(
        stage.zero_shifts[discount_specs[1].key], abs=1e-12)
    assert max(abs(stage.recomputed_par_quotes[key] - stage.target_par_quotes[key])
               for key in stage.zero_shifts) < 1e-8
    assert len(inverse.zero_shifts) == 3
    with pytest.raises(PrivateParStressInversionError, match="not bracketed"):
        stage_private_par_stress_conversion(
            request, specs, base, roles, at_par=True,
            lower_bound=0.0001, upper_bound=0.0002)


@pytest.mark.parametrize("stress,needle", [
    (STRESS.replace("<ShiftType>Absolute</ShiftType>", "<ShiftType>Relative</ShiftType>", 1),
     "absolute stress buckets"),
    (STRESS.replace("<Shifts>0,0.001,0</Shifts>", "<Shifts>0,0.001,0.001</Shifts>", 1),
     "agree across curve aliases"),
])
def test_rejects_relative_multiple_or_conflicting_alias_stress(tmp_path, stress, needle):
    with pytest.raises(UnsupportedInputError, match=needle):
        bind_private_par_stress_conversion_request(_source_case(tmp_path, stress=stress), _market())


def test_rejects_multiple_source_stress_cases(tmp_path):
    root = ET.fromstring(STRESS)
    first_node = root.find("./StressTest")
    assert first_node is not None
    second_node = ET.fromstring(ET.tostring(first_node))
    second_node.set("id", "second")
    root.append(second_node)
    stress = ET.tostring(root, encoding="unicode")
    with pytest.raises(UnsupportedInputError, match="exactly one source stress case"):
        bind_private_par_stress_conversion_request(_source_case(tmp_path, stress=stress), _market())


def test_accepts_only_empty_native_nonrate_placeholders(tmp_path):
    empty = STRESS.replace("</StressTest>",
                           "<SecuritySpreads/><RecoveryRates/><SurvivalProbabilities/></StressTest>")
    request = bind_private_par_stress_conversion_request(_source_case(tmp_path, stress=empty), _market())
    assert len(request.target_par_shifts) == 6
    populated = empty.replace("<SecuritySpreads/>", "<SecuritySpreads><SecuritySpread name='X'/></SecuritySpreads>")
    with pytest.raises(UnsupportedInputError, match="populated unsupported family"):
        bind_private_par_stress_conversion_request(_source_case(tmp_path / "populated", stress=populated), _market())


def test_rejects_active_companion_and_keeps_original_portfolio_source(tmp_path):
    with pytest.raises(UnsupportedInputError, match="cannot piggyback"):
        bind_private_par_stress_conversion_request(_source_case(tmp_path, other_active=True), _market())
    assert "matured" in (tmp_path / "Input" / "portfolio.xml").read_text()


def test_changed_source_is_refused_before_private_staging(tmp_path):
    request = bind_private_par_stress_conversion_request(_source_case(tmp_path), _market())
    request.source_paths["setup:portfolioFile"].write_text("<Portfolio/>")
    with pytest.raises(UnsupportedInputError, match="source changed after binding"):
        request.verify_source_files()
