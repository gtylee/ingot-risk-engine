from datetime import date
from pathlib import Path

import pytest

from ingot.ore_definitions import SimulationXmlError, parse_simulation_xml


FIXTURE = (
    Path(__file__).parents[2]
    / "fixtures"
    / "ore_definitions"
    / "minimal_simulation.xml"
)
BASE_XML = FIXTURE.read_text()


def _parameters(grid: str, *, extra: str = "", day_counter: str = "") -> str:
    dc = f"<DayCounter>{day_counter}</DayCounter>" if day_counter else ""
    return f"""
    <Simulation><Parameters>
      <Calendar>TARGET</Calendar>{dc}<Grid>{grid}</Grid>
      <Sequence>SobolBrownianBridge</Sequence><Seed>7</Seed><Samples>16</Samples>
      {extra}
    </Parameters></Simulation>
    """


def test_minimal_raw_xml_resolves_exact_fields_and_grid():
    result = parse_simulation_xml(FIXTURE, valuation_date=date(2024, 1, 31))

    assert result.parameters is not None
    assert result.parameters.calendar == "TARGET"
    assert result.parameters.day_counter == "Actual/Actual (ISDA)"
    assert result.parameters.sequence == "MersenneTwister"
    assert result.parameters.seed == 17
    assert result.parameters.samples == 128
    assert result.parameters.discretization == "Exact"
    assert result.parameters.date_grid is not None
    grid = result.parameters.date_grid
    assert grid.dates == (
        date(2024, 1, 31),
        date(2024, 2, 29),
        date(2024, 7, 31),
        date(2025, 1, 31),
    )
    assert grid.model_times == pytest.approx(
        (0.0, 29 / 366, 182 / 366, 336 / 366 + 30 / 365),
    )
    assert grid.source_to_grid_indices == (1, 2, 3)

    model = result.cross_asset_model
    assert model is not None
    assert model.domestic_currency == "EUR"
    assert model.discretization == "Exact"
    assert model.resolved_interest_rate_models["EUR"].source_qualifier == "EUR"
    assert model.resolved_interest_rate_models["USD"].source_qualifier == "default"
    assert model.resolved_interest_rate_models["EUR"].model.volatility.initial_values == (0.015,)
    assert model.resolved_interest_rate_models["EUR"].model.volatility.values_role == "fixed"
    assert model.resolved_interest_rate_models["USD"].model.volatility.values_role == "fixed"
    assert model.resolved_interest_rate_models["EUR"].model.float_spread_mapping == "proRata"
    assert model.correlations[0].value == pytest.approx(0.25)

    market = result.market
    assert market is not None
    assert market.default_interpolation == "LogLinear"
    assert market.default_extrapolation == "FlatFwd"
    assert market.indices == ("EUR-EURIBOR-6M",)
    assert market.yield_curve_configurations[0].curve == "default"
    assert [p.source for p in market.yield_curve_configurations[0].tenors] == [
        "1M", "3M", "6M", "1Y",
    ]
    assert [(n.section, n.coordinate, n.field) for n in market.volatility_node_tenors] == [
        ("SwaptionVolatilities", "EUR", "Expiries"),
        ("SwaptionVolatilities", "EUR", "Terms"),
    ]
    assert market.recorded_data[0].name == "BaseCurrency"
    assert result.execution_capability.can_execute_simulation_xml is False
    assert any("MersenneTwister" in reason for reason in result.execution_capability.reasons)


def test_missing_day_counter_resolves_to_actual_actual_isda():
    xml = _parameters("1Y")
    result = parse_simulation_xml(xml, valuation_date=date(2024, 1, 1))
    assert result.parameters is not None
    assert result.parameters.day_counter == "Actual/Actual (ISDA)"
    assert result.parameters.date_grid is not None
    # TARGET moves New Year's Day 2025 to Jan 2, so ISDA accrues 366/366 + 1/365.
    assert result.parameters.date_grid.model_times == pytest.approx((0.0, 1.0 + 1 / 365))


def test_supported_day_counter_alias_and_joint_calendar_parse():
    day_counter = parse_simulation_xml(
        _parameters("1Y", day_counter="30/360"),
        valuation_date=date(2025, 1, 3),
    )
    assert day_counter.parameters is not None
    assert day_counter.parameters.date_grid is not None
    assert day_counter.parameters.date_grid.day_counter_name.startswith("30/360")

    joint = parse_simulation_xml(
        _parameters("1D").replace(
            "<Calendar>TARGET</Calendar>", "<Calendar>JoinBusinessDays(TARGET,UK)</Calendar>",
        ),
        valuation_date=date(2025, 1, 3),
    )
    assert joint.parameters is not None and joint.parameters.date_grid is not None
    assert joint.parameters.date_grid.future_pillars == (date(2025, 1, 6),)


def test_uniform_daily_grid_uses_working_days():
    result = parse_simulation_xml(
        _parameters("5,1D", day_counter="Actual/365 (Fixed)"),
        valuation_date=date(2025, 1, 3),
    )
    assert result.parameters is not None
    grid = result.parameters.date_grid
    assert grid is not None
    assert grid.future_pillars == (
        date(2025, 1, 6),
        date(2025, 1, 7),
        date(2025, 1, 8),
        date(2025, 1, 9),
        date(2025, 1, 10),
    )
    assert grid.dates[0] == date(2025, 1, 3)
    assert grid.model_times[0] == 0.0
    assert tuple(p.source for p in grid.source_periods) == (
        "3D", "4D", "5D", "6D", "7D",
    )


def test_uniform_six_month_pillars_are_future_dates_with_separate_t0():
    result = parse_simulation_xml(_parameters("2,6M"), valuation_date=date(2025, 1, 31))
    assert result.parameters is not None and result.parameters.date_grid is not None
    grid = result.parameters.date_grid
    assert grid.dates == (
        date(2025, 1, 31),
        date(2025, 7, 31),
        date(2026, 2, 2),
    )
    assert grid.model_times[0] == 0.0
    assert grid.source_to_grid_indices == (1, 2)


def test_explicit_day_tenors_adjust_and_merge_duplicate_dates_with_mapping():
    result = parse_simulation_xml(_parameters("1D,3D,4D"), valuation_date=date(2025, 1, 3))
    assert result.parameters is not None
    grid = result.parameters.date_grid
    assert grid is not None
    assert grid.dates == (date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7))
    assert grid.source_to_grid_indices == (1, 1, 2)


def test_uniform_working_day_grid_differs_from_explicit_calendar_day_tenors():
    uniform = parse_simulation_xml(_parameters("2,1D"), valuation_date=date(2025, 1, 3))
    explicit = parse_simulation_xml(_parameters("1D,2D"), valuation_date=date(2025, 1, 3))
    assert uniform.parameters is not None and uniform.parameters.date_grid is not None
    assert explicit.parameters is not None and explicit.parameters.date_grid is not None
    assert uniform.parameters.date_grid.future_pillars == (
        date(2025, 1, 6), date(2025, 1, 7),
    )
    assert explicit.parameters.date_grid.future_pillars == (date(2025, 1, 6),)
    assert explicit.parameters.date_grid.source_to_grid_indices == (1, 1)


def test_month_end_and_leap_day_are_calendar_adjusted():
    result = parse_simulation_xml(_parameters("1M,2M"), valuation_date=date(2024, 1, 31))
    assert result.parameters is not None and result.parameters.date_grid is not None
    assert result.parameters.date_grid.future_pillars == (
        date(2024, 2, 29),
        date(2024, 4, 2),
    )


def test_explicit_tenors_must_keep_order_after_adjustment():
    with pytest.raises(SimulationXmlError, match="preserve the input tenor order"):
        parse_simulation_xml(_parameters("1Y,6M"), valuation_date=date(2025, 1, 3))


def test_close_out_dates_keep_zero_lag_event_pairing_separate_from_calendar_grid():
    xml = _parameters("1D,3D,4D", extra="<CloseOutLag>0D</CloseOutLag><MporMode>StickyDate</MporMode>")
    result = parse_simulation_xml(xml, valuation_date=date(2025, 1, 3))
    assert result.parameters is not None and result.parameters.date_grid is not None
    close_grid = result.parameters.date_grid.close_out_grid
    assert close_grid is not None
    assert close_grid.mode == "StickyDate"
    assert close_grid.valuation_dates == (date(2025, 1, 6),)
    assert close_grid.close_out_dates == (date(2025, 1, 7),)
    assert close_grid.dates == (date(2025, 1, 6), date(2025, 1, 7))
    reasons = " ".join(result.execution_capability.reasons)
    assert "CloseOutLag" in reasons
    assert "StickyDate" in reasons


def test_positive_close_out_lag_uses_calendar_dates_for_each_valuation_event():
    xml = _parameters("1D,3D,4D", extra="<CloseOutLag>2D</CloseOutLag>")
    result = parse_simulation_xml(xml, valuation_date=date(2025, 1, 3))
    assert result.parameters is not None and result.parameters.date_grid is not None
    close_grid = result.parameters.date_grid.close_out_grid
    assert close_grid is not None
    assert close_grid.valuation_dates == (date(2025, 1, 6), date(2025, 1, 7))
    assert close_grid.close_out_dates == (date(2025, 1, 8), date(2025, 1, 9))
    assert close_grid.valuation_to_close_out == (
        (date(2025, 1, 6), date(2025, 1, 8)),
        (date(2025, 1, 7), date(2025, 1, 9)),
    )


def test_nonzero_shift_horizon_and_calibration_are_preserved_but_gated():
    shift_xml = BASE_XML.replace("<ShiftHorizon>0</ShiftHorizon>", "<ShiftHorizon>0.5</ShiftHorizon>")
    shift = parse_simulation_xml(shift_xml, valuation_date=date(2024, 1, 31))
    assert shift.cross_asset_model is not None
    assert shift.cross_asset_model.resolved_interest_rate_models["USD"].model.shift_horizon == 0.5
    assert any("ShiftHorizon=0.5" in r for r in shift.execution_capability.reasons)

    calibration_xml = BASE_XML.replace("<Calibrate>false</Calibrate>", "<Calibrate>true</Calibrate>", 1)
    calibrated = parse_simulation_xml(calibration_xml, valuation_date=date(2024, 1, 31))
    assert calibrated.cross_asset_model is not None
    spec = calibrated.cross_asset_model.resolved_interest_rate_models["USD"].model
    assert spec.volatility.values_role == "calibration_starting_values"
    assert any("not validated or performed" in r for r in calibrated.execution_capability.reasons)


def test_market_only_file_is_accepted_without_scenario_execution_fields():
    xml = """
    <Simulation><Market>
      <BaseCurrency>EUR</BaseCurrency>
      <YieldCurves><Configuration>
        <Tenors>1M,1Y</Tenors><Interpolation>LogLinear</Interpolation>
      </Configuration></YieldCurves>
    </Market></Simulation>
    """
    result = parse_simulation_xml(xml)
    assert result.parameters is None
    assert result.cross_asset_model is None
    assert result.market is not None
    assert result.market.base_currency == "EUR"
    assert any("Parameters is absent" in r for r in result.execution_capability.reasons)
    assert any("CrossAssetModel is absent" in r for r in result.execution_capability.reasons)


@pytest.mark.parametrize("sequence", ["Sobol", "Burley2020SobolBrownianBridge", "MersenneTwisterAntithetic"])
def test_other_native_sequences_are_preserved_and_blocked(sequence):
    xml = _parameters("1Y").replace(
        "<Sequence>SobolBrownianBridge</Sequence>", f"<Sequence>{sequence}</Sequence>",
    )
    result = parse_simulation_xml(xml, valuation_date=date(2025, 1, 3))
    assert result.parameters is not None
    assert result.parameters.sequence == sequence
    assert any("not mapped" in r for r in result.execution_capability.reasons)


@pytest.mark.parametrize(
    ("xml", "message"),
    [
        (_parameters("3Q"), "invalid period"),
        (_parameters("1Y").replace("<Calendar>TARGET</Calendar>", "<Calendar>MadeUpCalendar</Calendar>"), "unsupported calendar"),
        (_parameters("1Y", extra="<UnknownField>1</UnknownField>"), "unknown Parameters field"),
        (_parameters("1Y").replace("<Samples>16</Samples>", "<Samples>0</Samples>"), "Samples must be positive"),
        (_parameters("1Y").replace("<Sequence>SobolBrownianBridge</Sequence>", "<Sequence>FastSobol</Sequence>"), "unsupported sequence"),
        ("<Simulation><Unexpected/></Simulation>", "unknown Simulation field"),
        ("<Simulation><Market><Unknown/></Market></Simulation>", "unknown Market field"),
        (BASE_XML.replace("<Measure>LGM</Measure>", "<Measure>LGM</Measure><UnknownField/>"), "unknown CrossAssetModel field"),
        (BASE_XML.replace('factor1="IR:EUR"', 'factor1="IR:EUR" extra="x"'), "unknown Correlation attribute"),
        (BASE_XML.replace("<Volatility>", "<Volatility><Unexpected/>"), "unknown Volatility field"),
        (BASE_XML.replace(">0.25</Correlation>", ">1.25</Correlation>"), "between -1 and 1"),
        (BASE_XML.replace("<BootstrapTolerance>0.0001</BootstrapTolerance>", "<BootstrapTolerance>0</BootstrapTolerance>"), "BootstrapTolerance must be finite and positive"),
        (_parameters("1Y", extra="<MporMode>CalendarDate</MporMode>"), "unknown MporMode"),
        (BASE_XML.replace("<ShiftHorizon>0</ShiftHorizon>", "<ShiftHorizon>-0.5</ShiftHorizon>"), "ShiftHorizon must be finite and non-negative"),
    ],
)
def test_malformed_unknown_and_economic_fields_fail_closed(xml, message):
    with pytest.raises(SimulationXmlError, match=message):
        parse_simulation_xml(xml, valuation_date=date(2024, 1, 31))


def test_market_record_retains_original_attributes_and_raw_children():
    result = parse_simulation_xml(FIXTURE)
    assert result.market is not None
    swaption = next(node for node in result.market.recorded_data if node.name == "SwaptionVolatilities")
    expiries = next(child for child in swaption.children if child.name == "Expiries")
    assert expiries.attributes == (("key", "EUR"),)
    assert expiries.text == "1Y,2Y"


def test_pinned_ore_legacy_scenario_and_nondefault_sobol_options():
    base = parse_simulation_xml(_parameters("2,1M")).parameters
    legacy = parse_simulation_xml(_parameters("2,1M", extra="<Scenario>Simple</Scenario>")).parameters
    assert base == legacy
    assert (base.ordering, base.direction_integers) == ("Steps", "JoeKuoD7")
    alt = parse_simulation_xml(_parameters("2,1M", extra="<Ordering>Factors</Ordering><DirectionIntegers>Kuo3</DirectionIntegers>")).parameters
    assert (alt.ordering, alt.direction_integers) == ("Factors", "Kuo3")


@pytest.mark.parametrize("tag,value", [("Ordering","steps"),("Ordering",""),("DirectionIntegers","JoeKuoD8"),("DirectionIntegers","")])
def test_explicit_bad_sobol_option_is_not_a_default(tag, value):
    with pytest.raises(SimulationXmlError, match=tag):
        parse_simulation_xml(_parameters("2,1M", extra=f"<{tag}>{value}</{tag}>"))


def test_nondefault_valid_sobol_is_not_silently_executed_as_default():
    from ingot.adapters.model_inputs.sobol_bridge import sobol_bridge_from_ore_parameters
    parameters = parse_simulation_xml(_parameters("2,1M", extra="<Ordering>Diagonal</Ordering>"),
                                      valuation_date=date(2024, 1, 31)).parameters
    with pytest.raises(ValueError, match="unsupported ORE Sobol ordering"):
        sobol_bridge_from_ore_parameters(parameters, factor_order=("IR:USD",), process_role="test")
