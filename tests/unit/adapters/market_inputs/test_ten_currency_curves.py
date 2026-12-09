"""Source-configured ten-currency dual-curve closure, no recorded outputs."""
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.market.curves import build_helper_curve_with_evidence


ROOT = Path(__file__).resolve().parents[3] / "fixtures/ten_currency_curves/Input"
CURRENCIES = {"CAD", "USD", "EUR", "GBP", "CHF", "JPY", "AUD", "NZD", "SGD", "HKD"}


def test_all_ten_local_discount_and_term_curves_calibrate_from_raw_inputs():
    request = read_request(ROOT / "ore.xml")
    snapshot = load_market_snapshot(request)
    market = build_source_bound_market(request, snapshot)
    assert set(market.discount_curves) == CURRENCIES
    assert len(market.forwarding_curves) == len(CURRENCIES)
    assert len(snapshot.fx_spots) == 9
    assert len(snapshot.curve_specs) == 20
    curves = {snapshot.currency_discount_curves[k]: v for k, v in market.discount_curves.items()}
    curves.update({snapshot.index_forward_curves[k]: v for k, v in market.forwarding_curves.items()})
    count = 0
    for curve_id, spec in snapshot.curve_specs.items():
        dependency = spec.discount_curve_id
        dependencies = {dependency: curves[dependency]} if dependency != curve_id and dependency else {}
        selected = {q.quote_id: snapshot.quote_values[q.quote_id] for q in spec.quote_specs}
        candidate, pillars = build_helper_curve_with_evidence(
            snapshot.asof, spec, selected, dependency_curves=dependencies)
        assert len(pillars) == len(selected)
        assert max(abs(p.residual) for p in pillars) < 1e-8
        count += len(pillars)
        assert candidate.nodes() == curves[curve_id].nodes()
    assert count == 170
