"""Raw MarketRisk swaption and ATM matrix sensitivity regression."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
import csv
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.adapters.risk_inputs.market_risk_swaption_volatility import build_market_risk_swaption_volatility
from ingot.adapters.risk_inputs.market_risk_swaptions import reprice_market_risk_swaptions
from ingot.sensitivity.types import UnsupportedSensitivityError

SOURCE = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
REFERENCE = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi"


def label(shift):
    key = shift.key
    if key.kind == "SWAPTION_VOLATILITY":
        suffix = "/".join(key.coordinate_value(c) for c in ("expiry", "term", "strike"))
    elif key.kind == "FX_SPOT":
        suffix = "spot"
    else:
        suffix = key.coordinate_value("pillar") or key.coordinate_value("tenor")
    return f"{shift.label.ore_type}/{shift.label.name}/{shift.label.index}/{suffix}"


def actual_rows(valuation):
    trade = valuation.trades[0]
    labels = {shift.key: label(shift) for shift in valuation.shifts}
    rows = {(label(f.shift), ""): (f.delta_pnl, f.gamma_pnl)
            for f in trade.repricing.factors}
    rows.update({tuple(sorted(labels[k] for k in c.factors)): (0., c.cross_gamma_pnl)
                 for c in trade.repricing.crosses})
    scenarios = {(tuple(sorted(labels[k] for k in s.factors)), s.direction): s.npv
                 for s in trade.repricing.scenarios}
    return rows, scenarios, {labels[k]: v for k, v in trade.par_delta_pnl.items()}


def compare_rows(valuation, directory, *, par=False):
    trade = valuation.trades[0]
    actual, scenarios, par_deltas = actual_rows(valuation)
    with (directory / "sensitivity.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["#TradeId"] == trade.trade_id]
    assert len(rows) == 37
    for row in rows:
        key = tuple(sorted((row["Factor_1"], row["Factor_2"]))) if row["Factor_2"] else (row["Factor_1"], "")
        delta, gamma = actual[key]
        assert delta == pytest.approx(float(row["Delta"]), rel=0, abs=.00501)
        assert gamma == pytest.approx(float(row["Gamma"]), rel=0, abs=.00501)
        assert trade.repricing.base_npv == pytest.approx(float(row["Base NPV"]), rel=0, abs=.00501)
    with (directory / "scenario.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["#TradeId"] == trade.trade_id]
    assert len(rows) >= 622
    for row in rows:
        key = tuple(sorted(row["Factor"].split(":")))
        direction = {"Up": "up", "Down": "down", "Cross": "joint_up"}[row["Up/Down"]]
        assert scenarios[key, direction] == pytest.approx(float(row["Scenario NPV"]), rel=0, abs=.00501)
    if par:
        with (directory / "parsensitivity.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["#TradeId"] == trade.trade_id]
        assert len(rows) == 29
        for row in rows:
            assert par_deltas[row["Factor_1"]] == pytest.approx(float(row["Delta"]), rel=0, abs=.00501)
        with (directory / "npv.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["#TradeId"] == trade.trade_id]
        assert len(rows) == 1
        assert valuation.pricing_npvs[trade.trade_id] == pytest.approx(float(rows[0]["NPV(Base)"]), rel=0, abs=1e-6)


@pytest.mark.skipif(not SOURCE.is_file(), reason="original ORE inputs unavailable")
def test_swaption_matrix_relative_hats_on_distinct_simulation_grid():
    scope = build_market_risk_rates_fx_scope(SOURCE)
    vol = build_market_risk_swaption_volatility(scope, "EUR", "IR_Analytical")
    assert vol.simulation_expiries == ("6M", "1Y", "2Y", "3Y", "5Y", "10Y", "12Y", "15Y", "20Y")
    assert len(vol.shifts) == 12 and not vol.native_shift_size_available
    assert all(s.kind == "relative" and s.scheme == "forward" and s.size == .01 for s in vol.shifts)
    key = vol.shifts[-1].key
    nodes = dict(vol.base_nodes)
    nodes[key] *= 1.01
    base, up = vol.matrix(vol.base_nodes), vol.matrix(nodes)
    expiry = base.optionDateFromTenor(ql.Period("10Y"))
    term = ql.Period("10Y")
    assert up.volatility(expiry, term, 0.) == pytest.approx(base.volatility(expiry, term, 0.) * 1.01, abs=1e-14)
    expiry = base.optionDateFromTenor(ql.Period("5Y"))
    assert up.volatility(expiry, term, 0.) == pytest.approx(base.volatility(expiry, term, 0.), abs=1e-14)
    with pytest.raises(UnsupportedSensitivityError, match="missing|currency"):
        build_market_risk_swaption_volatility(scope, "CAD", "IR_Analytical")


@pytest.mark.skipif(not SOURCE.is_file() or not (REFERENCE / "sensitivity.csv").is_file(),
                    reason="original ORE input/reference unavailable")
def test_original_short_european_swaption_native_sensitivity_and_scenarios():
    valuation = reprice_market_risk_swaptions(SOURCE)
    assert len(valuation.trades) == 1
    assert len(valuation.shifts) == 125
    assert len(valuation.reported_shift_overrides) == 12
    assert all(v == 0 for v in valuation.reported_shift_overrides.values())
    assert valuation.pricing_npvs["SWAPTION"] == pytest.approx(-3090531.675961, rel=0, abs=1e-6)
    compare_rows(valuation, REFERENCE)
