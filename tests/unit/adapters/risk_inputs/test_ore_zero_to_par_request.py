from __future__ import annotations

from datetime import date
import csv
from copy import deepcopy
from io import StringIO
from pathlib import Path
import pytest
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.ore_zero_to_par_request import bind_private_zero_to_par_request
from ingot.errors import UnsupportedInputError
from ingot.market_types import (BuiltMarket, MarketSnapshot, ResolvedMarketRole,
                                ResolvedObjectMapping, SelectedCurveSpec)
from ingot.adapters.risk_inputs.ore_zero_to_par_private import SpreadedParCurveRole
from ingot.adapters.risk_inputs.ore_zero_to_par_private_runner import run_private_zero_to_par_report
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars
from ingot.market_builders.spreaded_stress_curve import SpreadedStressCurve
from ingot.sensitivity.par_instruments import RateParInstrument
import QuantLib as ql


SENSITIVITY = """<SensitivityAnalysis>
<DiscountCurves><DiscountCurve ccy="EUR"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
<ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,2Y</ShiftTenors>
<ParConversion><Instruments>OIS,OIS</Instruments><SingleCurve>true</SingleCurve>
<Conventions><Convention id="OIS">EurOis</Convention></Conventions></ParConversion>
</DiscountCurve></DiscountCurves>
<IndexCurves><IndexCurve index="EUR-ESTER"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
<ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,2Y</ShiftTenors>
<ParConversion><Instruments>OIS,OIS</Instruments><SingleCurve>true</SingleCurve>
<Conventions><Convention id="OIS">EurOis</Convention></Conventions></ParConversion>
</IndexCurve></IndexCurves><UseSpreadedTermStructures>true</UseSpreadedTermStructures>
</SensitivityAnalysis>"""

STRESS = """<StressTesting><UseSpreadedTermStructures>true</UseSpreadedTermStructures>
<StressTest id="selected"><ParShifts><IRCurves>false</IRCurves><SurvivalProbability>false</SurvivalProbability>
<CapFloorVolatilities>false</CapFloorVolatilities></ParShifts>
<DiscountCurves><DiscountCurve ccy="EUR"><ShiftType>Absolute</ShiftType><Shifts>0.01,0.02</Shifts>
<ShiftTenors>1Y,2Y</ShiftTenors></DiscountCurve></DiscountCurves>
<IndexCurves><IndexCurve index="EUR-ESTER"><ShiftType>Absolute</ShiftType><Shifts>0.01,0.02</Shifts>
<ShiftTenors>1Y,2Y</ShiftTenors></IndexCurve></IndexCurves>
</StressTest></StressTesting>"""

SIMULATION = """<Simulation><Market><Currencies><Currency>EUR</Currency></Currencies>
<YieldCurves><Configuration curve="">
<Tenors>1D,1M,1Y,10Y</Tenors><Interpolation>LogLinear</Interpolation><Extrapolation>FlatZero</Extrapolation>
</Configuration></YieldCurves><Indices><Index>EUR-ESTER</Index></Indices></Market></Simulation>"""


def _snapshot(*, index_curve: str = "EUR-ESTER") -> MarketSnapshot:
    spec = SelectedCurveSpec("EUR-ESTER", "EUR", "zero_rate", "LogLinear", "Actual/365 (Fixed)",
                             True, "FlatZero", ())
    selected = ResolvedMarketRole("pricing", "default", "default", {
        "DiscountingCurves": ResolvedObjectMapping("DiscountingCurves", "default",
                                                   {"EUR": "Yield/EUR/EUR-ESTER"}, {"EUR": "default"}),
        "IndexForwardingCurves": ResolvedObjectMapping("IndexForwardingCurves", "default",
                                                        {"EUR-ESTER": "Yield/EUR/EUR-ESTER"},
                                                        {"EUR-ESTER": "default"}),
    })
    return MarketSnapshot(date(2024, 3, 5), "EUR", {}, {}, {"EUR": "EUR-ESTER"},
                          {index_curve: "EUR-ESTER"}, {}, curve_specs={"EUR-ESTER": spec},
                          selected_market_role=selected,
                          source_sha256={"curve_config_file": "a" * 64, "market_data_file": "b" * 64})


def _case(tmp_path: Path, *, sensitivity: str = SENSITIVITY, stress: str = STRESS,
          simulation: str = SIMULATION, analytic: str = "") -> Path:
    input_dir = tmp_path / "Input"
    input_dir.mkdir(parents=True)
    for name, value in (("sensitivity.xml", sensitivity), ("stresstest.xml", stress),
                        ("simulation.xml", simulation), ("pricingengine.xml", "<PricingEngines/>"),
                        ("conventions.xml", "<Conventions/>")):
        (input_dir / name).write_text(value)
    extra = analytic or """<Parameter name="marketConfigFile">simulation.xml</Parameter>
<Parameter name="stressConfigFile">stresstest.xml</Parameter>
<Parameter name="sensitivityConfigFile">sensitivity.xml</Parameter>
<Parameter name="pricingEnginesFile">pricingengine.xml</Parameter>
<Parameter name="parShiftsFile">parshifts.csv</Parameter>"""
    ore = tmp_path / "ore.xml"
    ore.write_text(f"""<ORE><Setup><Parameter name="inputPath">Input</Parameter>
<Parameter name="conventionsFile">conventions.xml</Parameter></Setup><Analytics>
<Analytic type="zeroToParShift"><Parameter name="active">Y</Parameter>{extra}</Analytic>
</Analytics></ORE>""")
    return ore


def test_private_zero_par_binds_explicit_files_selected_alias_and_stress_values(tmp_path):
    ore = _case(tmp_path)
    request = bind_private_zero_to_par_request(ore, _snapshot())
    assert request.case_id == "selected"
    assert request.discount.curve_id == request.index.curve_id == "EUR-ESTER"
    assert request.discount.source_reference == request.index.source_reference == "Yield/EUR/EUR-ESTER"
    assert request.discount.keys[1].kind == "DISCOUNT_CURVE"
    assert request.index.keys[1].kind == "INDEX_CURVE"
    assert request.discount.stress_shifts == request.index.stress_shifts == (0.01, 0.02)
    assert request.simulation_curve_tenors == ("1D", "1M", "1Y", "10Y")
    assert request.par_shifts_filename == "parshifts.csv"
    assert set(request.source_paths) == {"ore", "simulation", "stress", "sensitivity", "pricing_engines", "conventions"}
    assert set(request.source_sha256) == set(request.source_paths)
    assert request.market_source_sha256["curve_config_file"] == "a" * 64
    request.verify_source_files()


def test_private_zero_par_rejects_absent_explicit_dependency(tmp_path):
    missing = """<Parameter name="marketConfigFile">simulation.xml</Parameter>
<Parameter name="stressConfigFile">stresstest.xml</Parameter>
<Parameter name="sensitivityConfigFile">sensitivity.xml</Parameter>
<Parameter name="parShiftsFile">parshifts.csv</Parameter>"""
    ore = _case(tmp_path, analytic=missing)
    with pytest.raises(UnsupportedInputError, match="missing an explicit dependency"):
        bind_private_zero_to_par_request(ore, _snapshot())


def test_private_zero_par_rejects_other_curves_or_nonaliased_market(tmp_path):
    extra_curve = SENSITIVITY.replace(
        "</DiscountCurves>",
        "<DiscountCurve ccy=\"USD\"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>"
        "<ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y</ShiftTenors></DiscountCurve></DiscountCurves>",
    )
    ore = _case(tmp_path, sensitivity=extra_curve)
    with pytest.raises(UnsupportedInputError, match="exactly one discount and one index"):
        bind_private_zero_to_par_request(ore, _snapshot())

    ore = _case(tmp_path / "alias", )
    with pytest.raises(UnsupportedInputError, match="selected source curve"):
        bind_private_zero_to_par_request(ore, _snapshot(index_curve="OTHER"))


def test_private_zero_par_rejects_misaligned_stress_tenors_and_shift_type(tmp_path):
    bad_tenor = STRESS.replace("<ShiftTenors>1Y,2Y</ShiftTenors></IndexCurve>",
                               "<ShiftTenors>1Y,3Y</ShiftTenors></IndexCurve>")
    ore = _case(tmp_path, stress=bad_tenor)
    with pytest.raises(UnsupportedInputError, match="buckets do not match"):
        bind_private_zero_to_par_request(ore, _snapshot())

    ore = _case(tmp_path / "type", stress=STRESS.replace(
        '<IndexCurve index="EUR-ESTER"><ShiftType>Absolute</ShiftType>',
        '<IndexCurve index="EUR-ESTER"><ShiftType>Relative</ShiftType>'))
    with pytest.raises(UnsupportedInputError, match="shift definitions"):
        bind_private_zero_to_par_request(ore, _snapshot())


def test_private_zero_par_rejects_multiple_stress_cases_even_with_selector(tmp_path):
    stress_root = ET.fromstring(STRESS)
    second = deepcopy(stress_root.find("./StressTest"))
    second.set("id", "other")
    stress_root.append(second)
    multi = ET.tostring(stress_root, encoding="unicode")
    analytic = """<Parameter name="marketConfigFile">simulation.xml</Parameter>
<Parameter name="stressConfigFile">stresstest.xml</Parameter>
<Parameter name="sensitivityConfigFile">sensitivity.xml</Parameter>
<Parameter name="pricingEnginesFile">pricingengine.xml</Parameter>
<Parameter name="parShiftsFile">parshifts.csv</Parameter>
<Parameter name="stressTest">selected</Parameter>"""
    ore = _case(tmp_path, stress=multi, analytic=analytic)
    with pytest.raises(UnsupportedInputError, match="exactly one stress case"):
        bind_private_zero_to_par_request(ore, _snapshot())


@pytest.mark.parametrize("currencies", (
    "<Currency>EUR</Currency><Currency>USD</Currency>", "<Currency>USD</Currency>",
))
def test_private_zero_par_rejects_simulation_discount_currency_mismatch(tmp_path, currencies):
    simulation = SIMULATION.replace("<Currency>EUR</Currency>", currencies)
    ore = _case(tmp_path / str(len(currencies)), simulation=simulation)
    with pytest.raises(UnsupportedInputError, match="discount currency set"):
        bind_private_zero_to_par_request(ore, _snapshot())


def test_private_zero_par_rejects_simulation_index_set_mismatch(tmp_path):
    simulation = SIMULATION.replace("<Index>EUR-ESTER</Index>",
                                    "<Index>EUR-EURIBOR-6M</Index>")
    ore = _case(tmp_path, simulation=simulation)
    with pytest.raises(UnsupportedInputError, match="simulation market index/grid"):
        bind_private_zero_to_par_request(ore, _snapshot())


def test_private_zero_par_allows_native_empty_placeholders_and_rejects_populated_ones(tmp_path):
    empty = STRESS.replace("</StressTest>",
                           "<RecoveryRates/><SecuritySpreads/><SurvivalProbabilities/></StressTest>")
    ore = _case(tmp_path, stress=empty)
    request = bind_private_zero_to_par_request(ore, _snapshot())
    request.verify_source_files()
    request.source_paths["stress"].write_text(STRESS + "\n")
    with pytest.raises(UnsupportedInputError, match="changed after binding"):
        request.verify_source_files()

    populated = STRESS.replace("</StressTest>",
                               "<SecuritySpreads><SecuritySpread name=\"X\"/></SecuritySpreads></StressTest>")
    ore = _case(tmp_path / "populated", stress=populated)
    with pytest.raises(UnsupportedInputError, match="unsupported active placeholder"):
        bind_private_zero_to_par_request(ore, _snapshot())


def _stage_inputs(request):
    asof = ql.Date(5, 3, 2024)
    ql.Settings.instance().evaluationDate = asof
    dc = ql.Actual365Fixed()
    source = ql.FlatForward(asof, 0.03, dc)
    source.enableExtrapolation()
    base = BuiltMarket(date(2024, 3, 5), "EUR", {"EUR": source}, {"EUR-ESTER": source}, {}, {}, {
        "discount:EUR": {"object_reference": "Yield/EUR/EUR-ESTER", "source_sha256": {"curve": "a" * 64}},
        "forward:EUR-ESTER": {"object_reference": "Yield/EUR/EUR-ESTER", "source_sha256": {"curve": "a" * 64}},
    })
    specs = tuple(RateParInstrument(key, key.coordinate_value("pillar" if key.kind == "DISCOUNT_CURVE" else "tenor"),
                                    "OIS", "EUR-ESTER-OIS", "EUR", "EUR-ESTER", False)
                  for axis in (request.discount, request.index) for key in axis.keys)
    _, pillars = par_quotes_and_pillars(specs, base, at_par=True)
    dates = tuple(sorted(set(pillars.values())))
    grid_times = tuple(dc.yearFraction(asof, item) for item in dates)
    grid_dfs = tuple(source.discount(item) for item in dates)
    shift_times = tuple(dc.yearFraction(asof, ql.NullCalendar().advance(asof, ql.Period(t)))
                        for t in request.discount.tenors)
    query_dates = tuple(asof + n for n in range(366 * 5))
    query_times = tuple(dc.yearFraction(asof, item) for item in query_dates)
    query_dfs = tuple(source.discount(item) for item in query_dates)
    state = SpreadedStressCurve("Yield/EUR/EUR-ESTER", "a" * 64, grid_times, grid_dfs,
                                shift_times, request.discount.stress_shifts, request.discount.stress_shift_type,
                                query_times, query_dfs, "LogLinear", "FlatZero")
    roles = (SpreadedParCurveRole("discount", "EUR", state, query_dates),
             SpreadedParCurveRole("forward", "EUR-ESTER", state, query_dates))
    return specs, base, roles


def test_private_zero_par_runner_matches_native_report_schema_and_stages_only_in_memory(tmp_path):
    request = bind_private_zero_to_par_request(_case(tmp_path), _snapshot())
    specs, base, roles = _stage_inputs(request)
    stage = run_private_zero_to_par_report(request, specs, base, roles, at_par=True)
    rows = list(csv.DictReader(StringIO(stage.content)))
    assert stage.report_name == "parshifts"
    assert stage.filename == "parshifts.csv"
    assert stage.content.startswith("#ScenarioLabel,ParKey,ParShift\n")
    assert len(rows) == len(stage.row_keys) and stage.row_keys
    assert {row["#ScenarioLabel"] for row in rows} == {"selected"}
    assert {row["ParKey"] for row in rows} == set(stage.row_keys)
    assert all(len(row["ParShift"].partition(".")[2]) == 6 for row in rows)
    assert not (tmp_path / "Output").exists()

    wrong_state = SpreadedStressCurve(
        roles[0].state.curve_id, roles[0].state.source_sha256, roles[0].state.grid_times,
        roles[0].state.base_discounts, roles[0].state.shift_times, (0.0, 0.0),
        roles[0].state.shift_type, roles[0].state.query_times,
        roles[0].state.query_base_discounts, roles[0].state.interpolation,
        roles[0].state.extrapolation,
    )
    invalid = (SpreadedParCurveRole("discount", "EUR", wrong_state, roles[0].query_dates),
               SpreadedParCurveRole("forward", "EUR-ESTER", wrong_state, roles[1].query_dates))
    with pytest.raises(ValueError, match="stress values differ"):
        run_private_zero_to_par_report(request, specs, base, invalid, at_par=True)
    assert not (tmp_path / "Output").exists()
