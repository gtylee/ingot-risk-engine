from __future__ import annotations

from dataclasses import replace

import pytest

from ingot.market_risk.xva_sensitivity import (
    XvaEntity,
    XvaScenarioValuation,
    reprice_xva_sensitivities,
)
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


def _shift(key, *, scheme="central", size=0.1):
    return ResolvedShift(
        key=key,
        label=OREFactorLabel("IndexCurve", key.qualifier, 0),
        source_key=QuoteKey("configured-source"),
        source_role="simulation",
        representation="zero_rate",
        unit="decimal",
        currency="EUR",
        domain="interest_rate",
        size=size,
        kind="absolute",
        scheme=scheme,
        target_size=size,
    )


def test_xva_repricing_uses_common_draws_and_computes_component_deltas_and_gammas():
    rate = RiskFactorKey("INDEX_CURVE", "EUR-IBOR-6M", {"tenor": "5Y"})
    entity = XvaEntity("NET-A")
    trade = XvaEntity("NET-A", "TRADE-1")
    calls = []

    def evaluate(factors):
        value = factors[rate]
        calls.append(value)
        return XvaScenarioValuation(
            valuation_id=f"state-{value:.2f}",
            draws_id="draws-42",
            path_ids=(0, 1, 2),
            reporting_currency="eur",
            values={
                entity: {"CVA": 100.0 + 10.0 * value + 2.0 * value**2, "DVA": 20.0},
                trade: {"CVA": 60.0 + 4.0 * value, "DVA": 10.0},
            },
        )

    result = reprice_xva_sensitivities(
        shifts=(_shift(rate),), base_values={rate: 1.0}, compute_gamma=True, evaluate=evaluate)

    assert calls == [1.0, 1.1, 0.9]
    assert result.reporting_currency == "EUR"
    assert result.common_draws_id == "draws-42"
    assert result.path_ids == (0, 1, 2)
    assert len(result.scenarios) == 3
    net_cva = next(row for row in result.rows if row.entity == entity and row.component == "CVA")
    assert net_cva.base_value == pytest.approx(112.0)
    assert net_cva.delta_pnl == pytest.approx(1.4)
    assert net_cva.gamma_pnl == pytest.approx(0.04)
    assert next(row for row in result.rows if row.component == "DVA").delta_pnl == 0.0


def test_xva_repricing_rejects_changed_draw_order_or_entity_coverage():
    rate = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"tenor": "5Y"})
    entity = XvaEntity("NET-A")

    def evaluate(factors):
        bumped = factors[rate] > -1.0
        return XvaScenarioValuation(
            valuation_id="bumped" if bumped else "base",
            draws_id="different-draws" if bumped else "draws-42",
            path_ids=(0, 1) if not bumped else (1, 0),
            reporting_currency="EUR",
            values={entity: {"CVA": 1.0}},
        )

    with pytest.raises(UnsupportedSensitivityError, match="common draws"):
        reprice_xva_sensitivities(
            shifts=(_shift(rate, scheme="forward"),),
            base_values={rate: -1.0}, compute_gamma=False, evaluate=evaluate)


def test_xva_repricing_keeps_explicitly_absent_trade_components_absent():
    rate = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"tenor": "5Y"})
    net = XvaEntity("NET-A")
    trade = XvaEntity("NET-A", "TRADE-1")

    def evaluate(factors):
        return XvaScenarioValuation(
            valuation_id=f"{factors[rate]}", draws_id="draws", path_ids=(0, 1),
            reporting_currency="EUR", values={
                net: {"CVA": 1.0 + factors[rate]},
                trade: {"CVA": 0.5 + factors[rate], "COLVA": None},
            })

    result = reprice_xva_sensitivities(
        shifts=(_shift(rate, scheme="forward"),), base_values={rate: 0.0},
        compute_gamma=False, evaluate=evaluate)
    absent = next(row for row in result.rows if row.entity == trade and row.component == "COLVA")
    assert absent.base_value is absent.delta_pnl is absent.gamma_pnl is None


def test_xva_repricing_accepts_explicit_built_node_sources():
    rate = RiskFactorKey("INDEX_CURVE", "EUR-IBOR-6M", {"tenor": "5Y"})
    shift = _shift(rate)
    shift = replace(shift, source_key=BuiltNodeKey("node:EUR-IBOR-6M:5Y"))
    entity = XvaEntity("NET-A")

    result = reprice_xva_sensitivities(
        shifts=(shift,), base_values={rate: 0.02}, compute_gamma=False,
        evaluate=lambda values: XvaScenarioValuation(
            valuation_id="market-rebuilt", draws_id="draws", path_ids=(0,),
            reporting_currency="EUR", values={entity: {"CVA": 2.0}}))
    assert len(result.rows) == 1
