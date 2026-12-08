"""Native-format base/delta/gamma evidence for additional swap source risk."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
import csv
from pathlib import Path

import pytest

from ingot.adapters.risk_inputs.market_risk_basis_swaps import reprice_market_risk_basis_swaps
from ingot.adapters.risk_inputs.market_risk_ccs import reprice_market_risk_ccs
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import reprice_market_risk_rates_fx_scope

SOURCE = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
REFERENCE = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"


@pytest.fixture(scope="module")
def aligned():
    return reprice_market_risk_rates_fx_scope(SOURCE)


def _label(shift):
    label = shift.label
    suffix = "spot" if shift.key.kind == "FX_SPOT" else (
        shift.key.coordinate_value("pillar") or shift.key.coordinate_value("tenor"))
    return f"{label.ore_type}/{label.name}/{label.index}/{suffix}"


def _compare_native(trades):
    by_trade = {trade.trade_id: trade for trade in trades}
    native = [row for row in csv.DictReader(REFERENCE.open())
              if row.get("#TradeId", row.get("TradeId", "")) in by_trade]
    actual = {}
    for trade in trades:
        factors = {factor.shift.key: factor for factor in trade.repricing.factors}
        for factor in factors.values():
            if abs(factor.delta_pnl) <= 1e-6 and abs(factor.gamma_pnl or 0.0) <= 1e-6:
                continue
            actual[(trade.trade_id, _label(factor.shift), "")] = (factor.delta_pnl, factor.gamma_pnl)
        for cross in trade.repricing.crosses:
            if abs(cross.cross_gamma_pnl) > 1e-6:
                actual[(trade.trade_id, *(_label(factors[key].shift) for key in cross.factors))] = (0., cross.cross_gamma_pnl)
    native_keys = {(row.get("#TradeId", row.get("TradeId")), row["Factor_1"], row["Factor_2"]) for row in native}
    # Native C++ floating point cancellation can produce a zero-displayed
    # residual around the configured 1e-6 threshold. Compare visible economics.
    unmatched = set(actual) - native_keys
    assert all(abs(actual[key][0]) < .005 and abs(actual[key][1]) < .005 for key in unmatched)
    for row in native:
        key = (row.get("#TradeId", row.get("TradeId")), row["Factor_1"], row["Factor_2"])
        trade = by_trade[key[0]]
        delta, gamma = actual.get(key, (0., 0.))
        npv = trade.repricing.base_npv
        fx = trade.base_to_trade
        for value, field in ((npv,"Base NPV"), (delta,"Delta"), (gamma,"Gamma"),
                             (npv*fx,"Base NPV(Trade)"), (delta*fx,"Delta(Trade)"), (gamma*fx,"Gamma(Trade)")):
            assert value == pytest.approx(float(row[field]), abs=.005001), (key,field)
    return len(native)


@pytest.mark.skipif(not SOURCE.is_file() or not REFERENCE.is_file(), reason="raw input or native reference unavailable")
def test_source_cross_currency_swap_joint_calendar_and_reset_dependency(aligned):
    result = reprice_market_risk_ccs(SOURCE, aligned=aligned)
    assert len(result.trades) == 1
    assert _compare_native(result.trades) == 87
    assert len(result.excluded_trades) == 1
    assert "USD-LIBOR-6M" in result.excluded_trades[0][1]


@pytest.mark.skipif(not SOURCE.is_file() or not REFERENCE.is_file(), reason="raw input or native reference unavailable")
def test_source_in_advance_overnight_basis_and_geared_spread_leg(aligned):
    result = reprice_market_risk_basis_swaps(SOURCE, aligned=aligned)
    assert len(result.trades) == 2
    assert _compare_native(result.trades) == 115
    assert len(result.excluded_trades) == 1
    assert "simulation market omits index USD-SIFMA" in result.excluded_trades[0][1]


@pytest.mark.skipif(not SOURCE.is_file() or not REFERENCE.is_file(), reason="raw input or native reference unavailable")
def test_source_fx_reset_swap_with_compounded_tenor_basis_dependency():
    """The full reset closure includes the source USD six-month curve, not a proxy."""
    valuation = reprice_market_risk_rates_fx_scope(SOURCE, additional_index_names=("USD-LIBOR-6M",))
    assert len(valuation.base_nodes) == 129
    result = reprice_market_risk_ccs(SOURCE, aligned=valuation)
    assert len(result.trades) == 2 and not result.excluded_trades
    assert _compare_native(result.trades) == 231
    target = REFERENCE.with_name("scenario_par_rates.csv")
    native = {row["#ParKey"]: float(row["BaseParRate"]) for row in csv.DictReader(target.open())}
    for shift in valuation.scope.sensitivity.shifts:
        if shift.key.qualifier == "USD-LIBOR-6M":
            label = shift.label
            assert valuation.par_rates[shift.key] == pytest.approx(
                native[f"{label.ore_type}/{label.name}/{label.index}"], abs=5.1e-13)
