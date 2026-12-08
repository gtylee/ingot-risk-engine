"""Typed convergence boundary: original ordinary ORE portfolio and built market."""
from dataclasses import replace
from pathlib import Path

import pytest

from ingot import run
from ingot.adapters.native_request import native_swap_request_from_ore
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.pricing import price


def test_selected_loglinear_market_routes_to_equivalent_typed_native_request():
    request = read_request(Path("tests/fixtures/minimal_eur_swap/Input/ore.xml"))
    snapshot = load_market_snapshot(request)
    built = build_source_bound_market(request, snapshot)
    converted = native_swap_request_from_ore(request, snapshot, built)
    native = run(converted)
    legacy = price(request.context, request.portfolio,
                   evaluate_cashflows(request, compile_cashflow_specs(request), built), built)
    assert native.pricing.npvs == pytest.approx(legacy.npvs, abs=1e-8)
    assert len(native.pricing.cashflows) == len(legacy.cashflows)
    assert converted.market_configuration.discount_curves["EUR"] == snapshot.currency_discount_curves["EUR"]
    assert converted.market_configuration.projection_curves["EUR-EURIBOR-6M"] == snapshot.index_forward_curves["EUR-EURIBOR-6M"]
    base = {(row.flow.trade_id, row.flow.leg_no + 1, row.flow.cashflow_no): row.present_value
            for row in legacy.cashflows}
    assert {(row.trade_id, row.leg_number, row.cashflow_number): row.signed_npv
            for row in native.pricing.cashflows} == pytest.approx(base, abs=1e-8)

    selected = dict(snapshot.currency_discount_curves)
    selected["EUR"] = "renamed-without-rebuilding"
    with pytest.raises(ValueError, match="selected role/source"):
        native_swap_request_from_ore(request, replace(snapshot, currency_discount_curves=selected), built)
