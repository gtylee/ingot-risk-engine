"""Source-selected FX option risk against independent native report evidence."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.market_risk_fx_options import reprice_market_risk_fx_options
from ingot.adapters.risk_inputs.market_risk_fx_volatility import build_market_risk_fx_volatility
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.risk_factors import BuiltNodeKey, RiskFactorKey, OREFactorLabel
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError

SOURCE = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
REFERENCE = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"


@pytest.fixture(scope="module")
def valuation():
    return reprice_market_risk_fx_options(SOURCE)


def _label(shift):
    label = shift.label
    if shift.key.kind == "FX_VOLATILITY":
        suffix = f"{shift.key.coordinate_value('expiry')}/{shift.key.coordinate_value('strike')}"
    elif shift.key.kind == "FX_SPOT":
        suffix = "spot"
    else:
        suffix = shift.key.coordinate_value("pillar") or shift.key.coordinate_value("tenor")
    return f"{label.ore_type}/{label.name}/{label.index}/{suffix}"


@pytest.mark.skipif(not SOURCE.is_file() or not REFERENCE.is_file(), reason="original ORE raw input/reference unavailable")
def test_original_fx_options_all_nonzero_native_rate_spot_vol_and_cross_rows(valuation):
    native = [row for row in csv.DictReader(REFERENCE.open())
              if row.get("#TradeId", row.get("TradeId", "")) in {t.trade_id for t in valuation.trades}]
    assert len(native) == 14
    actual = {}
    assert len(valuation.aligned.base_nodes) == 113
    assert len(valuation.shifts) == 117
    assert len(valuation.reported_shift_overrides) == 4
    for trade in valuation.trades:
        factors = {factor.shift.key: factor for factor in trade.repricing.factors}
        for factor in factors.values():
            if abs(factor.delta_pnl) <= 1e-6 and abs(factor.gamma_pnl or 0.0) <= 1e-6:
                continue
            label = _label(factor.shift)
            actual[(trade.trade_id, label, "")] = (trade.repricing.base_npv, factor.delta_pnl,
                                                    factor.gamma_pnl, trade.base_to_trade)
            if factor.shift.key.kind == "FX_VOLATILITY":
                assert isinstance(factor.shift.source_key, BuiltNodeKey)
                assert factor.actual_shift > 0
                assert valuation.reported_shift_overrides[factor.shift.key] == 0
                assert trade.par_delta_pnl[factor.shift.key] == factor.delta_pnl
        for cross in trade.repricing.crosses:
            if abs(cross.cross_gamma_pnl) > 1e-6:
                labels = tuple(_label(factors[key].shift) for key in cross.factors)
                actual[(trade.trade_id, *labels)] = (trade.repricing.base_npv, 0.,
                                                     cross.cross_gamma_pnl, trade.base_to_trade)
    assert len(actual) == len(native)
    for row in native:
        key = (row.get("#TradeId", row.get("TradeId")), row["Factor_1"], row["Factor_2"])
        npv, delta, gamma, fx = actual[key]
        for value, name in ((npv, "Base NPV"), (delta, "Delta"), (gamma, "Gamma"),
                            (npv * fx, "Base NPV(Trade)"), (delta * fx, "Delta(Trade)"),
                            (gamma * fx, "Gamma(Trade)")):
            assert value == pytest.approx(float(row[name]), abs=.005001)


@pytest.mark.skipif(not SOURCE.is_file(), reason="original ORE raw inputs unavailable")
def test_volatility_source_shift_reprices_configured_atm_and_rejects_missing_pair():
    scope = build_market_risk_rates_fx_scope(SOURCE)
    vol = build_market_risk_fx_volatility(scope, "USDEUR")
    assert len(vol.source_quote_keys) == 7
    assert len(vol.simulation_dates) == 8
    assert len(vol.shifts) == 4
    assert not vol.native_shift_size_available
    last_date = vol.simulation_dates[-1]
    key = vol.shifts[-1].key
    base = dict(vol.base_nodes)
    up = dict(base)
    up[key] *= 1.01
    assert vol.variance(last_date, up) / vol.variance(last_date, base) == pytest.approx(1.01**2, abs=1e-13)
    with pytest.raises(UnsupportedSensitivityError, match="source|pair"):
        build_market_risk_fx_volatility(scope, "CADCHF")


@pytest.mark.parametrize("kind", ["FX_VOLATILITY", "EQUITY_VOLATILITY", "SURVIVAL_PROBABILITY"])
def test_typed_simulated_volatility_or_credit_built_nodes_are_not_raw_quotes(kind):
    key = RiskFactorKey(kind, "node", {"expiry": "5Y"})
    shift = ResolvedShift(key, OREFactorLabel("Built", "node", 0), BuiltNodeKey("grid/node/5Y"),
                          "configured", "decimal", "decimal", None, "test", .01, "relative", "forward")
    result = reprice_factor_sensitivities(shifts=(shift,), base_values={key: .2},
        compute_gamma=True, evaluate=lambda nodes: ScenarioValuation(nodes[key]**2, "sim-node"))
    assert result.factors[0].actual_shift == pytest.approx(.002)
    assert result.factors[0].delta_pnl == pytest.approx(.202**2 - .2**2)


@pytest.mark.skipif(not SOURCE.is_file(), reason="original ORE raw inputs unavailable")
def test_aligned_market_source_identity_is_immutable_and_rejects_mixed_sources(valuation, tmp_path):
    from dataclasses import replace
    from hashlib import sha256
    from ingot.adapters.risk_inputs.market_risk_source_identity import assert_market_risk_sources_unchanged

    aligned = valuation.aligned
    digests = aligned.source_sha256
    assert set(digests) == {"ore_xml", "portfolio_file", "pricing_engines_file", "sensitivity_file",
                           "simulation_file", "curve_config_file", "conventions_file", "market_config_file",
                           "market_data_file", "fixing_data_file"}
    assert digests["sensitivity_file"] == sha256(aligned.scope.sensitivity_file.read_bytes()).hexdigest()
    assert digests["ore_xml"] == sha256(SOURCE.read_bytes()).hexdigest()
    with pytest.raises(TypeError):
        digests["ore_xml"] = "modified"
    altered = tmp_path / "sensitivity.xml"
    altered.write_bytes(aligned.scope.sensitivity_file.read_bytes() + b"\n<!-- changed -->\n")
    bad = replace(aligned, scope=replace(aligned.scope, sensitivity_file=altered))
    with pytest.raises(UnsupportedSensitivityError, match="source identity changed"):
        assert_market_risk_sources_unchanged(bad)


@pytest.mark.skipif(not SOURCE.is_file(), reason="original ORE raw inputs unavailable")
def test_additional_index_scope_is_source_declared_and_default_unchanged():
    ordinary = build_market_risk_rates_fx_scope(SOURCE)
    assert len(ordinary.sensitivity.shifts) == 113
    expanded = build_market_risk_rates_fx_scope(SOURCE, additional_index_names=("USD-LIBOR-6M",))
    assert len(expanded.sensitivity.shifts) == 129
    assert {s.key for s in ordinary.sensitivity.shifts} < {s.key for s in expanded.sensitivity.shifts}
    with pytest.raises(UnsupportedSensitivityError, match="source-declared"):
        build_market_risk_rates_fx_scope(SOURCE, additional_index_names=("USD-SIFMA",))
