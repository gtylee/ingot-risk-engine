"""Source-bound t0 simulation curves for unchanged Exposure FRA input."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
from csv import DictReader
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.ore_exposure_simulation_market import (
    ExposureSimulationMarketError, build_exposure_fra_simulation_market)
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import price_exposure_fra_overnight_portfolio


SOURCE = NATIVE_ROOT / 'Examples/Exposure/Input/ore_fra.xml'
RECORDED = RECORDED_EXAMPLES / "Exposure/ExpectedOutput/fra"


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_tenor_samples_and_log_linear_interior_preserve_distinct_source_curves():
    market = assemble_exposure_market(SOURCE)
    simulated = build_exposure_fra_simulation_market(market)
    assert simulated.source_sha256 == "bd635f6d82f62494dc23cbc52d561a5165e9d3d656bfd2f3b4b8bc6c4805ed22"
    assert len(simulated.tenors) == 12
    original = market.roles["pricing"].discount_curves["EUR"]
    sampled = simulated.selected_role.discount_curves["EUR"]
    asof = ql.Date.from_date(market.asof)
    dates = [asof] + [asof + ql.Period(tenor) for tenor in simulated.tenors]
    assert tuple(original.discount(d) for d in dates) == pytest.approx(
        simulated.source_curve_fingerprints["discount:EUR"], abs=1e-14)
    assert all(sampled.discount(d) == pytest.approx(original.discount(d), abs=1e-14) for d in dates)
    middle = ql.Date(7, ql.January, 2028)
    lo, hi = asof + ql.Period("10Y"), asof + ql.Period("12Y")
    weight = sampled.dayCounter().yearFraction(lo, middle) / sampled.dayCounter().yearFraction(lo, hi)
    expected = original.discount(lo) ** (1 - weight) * original.discount(hi) ** weight
    assert sampled.discount(middle) == pytest.approx(expected, abs=1e-14)
    assert abs(sampled.discount(middle) - original.discount(middle)) > 1e-8
    assert market.roles["pricing"].discount_curves["EUR"] is original
    assert simulated.selected_role.index_curves["USD-FedFunds"] is simulated.selected_role.discount_curves["USD"]


@pytest.mark.skipif(not SOURCE.is_file() or not RECORDED.is_dir(), reason="pinned ORE evidence unavailable")
def test_raw_resampling_reproduces_four_recorded_cube_t0_values_to_euro():
    ordinary = price_exposure_fra_overnight_portfolio(SOURCE)
    t0 = price_exposure_fra_overnight_portfolio(SOURCE, simulation_market_t0=True)
    assert t0.market is not ordinary.market
    assert ordinary.curve_kind == "ordinary_pricing"
    assert ordinary.simulation_market is None
    assert ordinary.valuation_role is ordinary.market.roles["pricing"]
    assert t0.curve_kind == "source_resampled_simulation_t0"
    assert t0.simulation_market is not None
    assert t0.valuation_role is t0.simulation_market.selected_role
    assert t0.simulation_market.selected_role.selector.role == "simulation"
    assert t0.simulation_market.selected_role.selector.selected_configuration == t0.market.roles["simulation"].selector.selected_configuration
    assert t0.simulation_market.source_sha256 == "bd635f6d82f62494dc23cbc52d561a5165e9d3d656bfd2f3b4b8bc6c4805ed22"
    assert len(t0.valuation_digest) == 64 and t0.valuation_digest != ordinary.valuation_digest
    assert any(abs(t0.npv_base[k] - ordinary.npv_base[k]) > 100 for k in t0.npv_base)
    for trade, value in t0.npv_base.items():
        with (RECORDED / f"exposure_trade_{trade}.csv").open(newline="") as stream:
            row = next(DictReader(stream))
        assert row["#TradeId"] == trade
        assert row["Date"] == "2016-02-05" and float(row["Time"]) == 0
        recorded = float(row["EPE"]) - float(row["ENE"])
        assert abs(value - recorded) < 1.0
    assert any("separate report serialization" in item for item in t0.unfulfilled_analytics)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_simulation_adapter_rejects_other_source_and_unchanged_pricing_is_default(monkeypatch):
    market = assemble_exposure_market(SOURCE)
    from dataclasses import replace
    other_entrypoint = SOURCE.with_name("ore_fx.xml")
    other_paths = OreRunPaths.bind(other_entrypoint, ET.fromstring(other_entrypoint.read_bytes()))
    with pytest.raises(ExposureSimulationMarketError, match="unchanged Exposure FRA"):
        build_exposure_fra_simulation_market(
            replace(market, entrypoint=other_entrypoint, run_paths=other_paths))
    original_read = Path.read_bytes
    simulation = SOURCE.parent / "simulation.xml"
    def changed_simulation(path):
        data = original_read(path)
        return data.replace(b"<Interpolation>LogLinear</Interpolation>",
                            b"<Interpolation>LinearZero</Interpolation>") if path == simulation else data
    monkeypatch.setattr(Path, "read_bytes", changed_simulation)
    with pytest.raises(ExposureSimulationMarketError, match="changed after resolution"):
        build_exposure_fra_simulation_market(market)
    direct = price_exposure_fra_overnight_portfolio(SOURCE)
    assert direct.npv_base["fra1"] == pytest.approx(-1375389.0754839038, abs=1e-7)
