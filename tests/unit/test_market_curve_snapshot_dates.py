"""Raw helper-market outputs remain fixed across incompatible QL contexts."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market import build_model_clock_discount_views, build_model_clock_projection_view
from ingot.market.build import build_market_from_snapshot
from ingot.market.curves import build_helper_curve_with_evidence


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _curve_values(curve, dates):
    """Exact node and non-pillar evaluations, not only metadata."""
    return (
        curve.referenceDate().serialNumber(), curve.dayCounter().name(),
        curve.calendar().empty(), curve.allowsExtrapolation(),
        tuple((day.serialNumber(), value) for day, value in curve.nodes()),
        tuple(curve.discount(ql.Date.from_date(day)) for day in dates),
    )


def _market_values(market, dates):
    return (
        {key: _curve_values(curve, dates) for key, curve in market.discount_curves.items()},
        {key: _curve_values(curve, dates) for key, curve in market.forwarding_curves.items()},
        dict(market.fx_spots_asof), dict(market.fixings),
    )


@pytest.mark.parametrize("fixture", ["eur_ois_bootstrap", "gbp_usd_ois_bootstrap"])
def test_public_market_and_model_clock_views_are_date_stable(fixture):
    request = read_request(FIXTURES / fixture / "Input/ore.xml")
    snapshot = load_market_snapshot(request)
    # The same selected source curve must retain identity when used both as a
    # discount and as an index-forward object; no independent reconstruction.
    if fixture == "eur_ois_bootstrap":
        snapshot = replace(snapshot, index_forward_curves={
            **snapshot.index_forward_curves, "EUR-EONIA": snapshot.currency_discount_curves["EUR"]})
    dates = (request.context.asof, date(2017, 2, 8), date(2021, 2, 5), date(2024, 6, 30))
    projection_dates = dates[:2]
    view_dates = dates[:3] if fixture == "eur_ois_bootstrap" else projection_dates
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = ql.Date.from_date(request.context.asof)
        original = build_market_from_snapshot(request, snapshot)
        expected = _market_values(original, dates)
        public = build_model_clock_discount_views(original, tuple(original.discount_curves), view_dates)
        if fixture == "eur_ois_bootstrap":
            assert original.discount_curves["EUR"] is original.forwarding_curves["EUR-EONIA"]
            # Independently established baseline at the actual as-of context.
            assert public["EUR"].discount_date(date(2021, 2, 5)) == pytest.approx(
                .8964621135643717, abs=1e-13, rel=0.)
            projection = build_model_clock_projection_view(original, "EUR-EURIBOR-6M", projection_dates)
        for year in (2017, 2026, 2016):
            global_date = ql.Date(5, 2, year)
            settings.evaluationDate = global_date
            # A retained market should remain immutable even before a new
            # market is constructed under the conflicting process-wide date.
            assert _market_values(original, dates) == expected
            rebuilt = build_market_from_snapshot(request, snapshot)
            assert settings.evaluationDate == global_date
            assert _market_values(rebuilt, dates) == expected
            current = build_model_clock_discount_views(rebuilt, tuple(rebuilt.discount_curves), view_dates)
            for ccy, view in current.items():
                assert tuple(view.discount_date(day) for day in view_dates) == tuple(
                    public[ccy].discount_date(day) for day in view_dates)
            if fixture == "eur_ois_bootstrap":
                assert rebuilt.discount_curves["EUR"] is rebuilt.forwarding_curves["EUR-EONIA"]
                rebuilt_projection = build_model_clock_projection_view(rebuilt, "EUR-EURIBOR-6M", projection_dates)
                assert tuple(rebuilt_projection.discount_date(day) for day in projection_dates) == tuple(
                    projection.discount_date(day) for day in projection_dates)
    finally:
        settings.evaluationDate = previous


def test_helper_evidence_returns_fixed_nodes_with_original_extrapolation_policy():
    request = read_request(FIXTURES / "eur_ois_bootstrap/Input/ore.xml")
    snapshot = load_market_snapshot(request)
    spec = replace(snapshot.curve_specs[snapshot.currency_discount_curves["EUR"]], extrapolate=False)
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = ql.Date(5, 2, 2016)
        original, evidence = build_helper_curve_with_evidence(snapshot.asof, spec, snapshot.quote_values)
        expected = _curve_values(original, (snapshot.asof, date(2017, 6, 1), date(2021, 2, 5)))
        assert len(evidence) == 7
        assert max(abs(pillar.residual) for pillar in evidence) < 1e-8
        assert not original.allowsExtrapolation()
        with pytest.raises(RuntimeError, match="past max curve time"):
            original.discount(ql.Date(6, 2, 2036))
        settings.evaluationDate = ql.Date(5, 2, 2026)
        rebuilt, rebuilt_evidence = build_helper_curve_with_evidence(snapshot.asof, spec, snapshot.quote_values)
        assert settings.evaluationDate == ql.Date(5, 2, 2026)
        assert rebuilt_evidence == evidence
        assert _curve_values(rebuilt, (snapshot.asof, date(2017, 6, 1), date(2021, 2, 5))) == expected
        assert _curve_values(original, (snapshot.asof, date(2017, 6, 1), date(2021, 2, 5))) == expected
    finally:
        settings.evaluationDate = previous


def test_market_snapshot_reads_csv_quote_records_without_changing_quote_values(tmp_path):
    request = read_request(FIXTURES / "eur_ois_bootstrap/Input/ore.xml")
    whitespace = load_market_snapshot(request)
    csv_path = tmp_path / "marketdata.csv"
    records = []
    for line in request.market_data_file.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        date_text, quote_id, value = line.split()
        if len(date_text) == 8:
            date_text = f"{date_text[:4]}-{date_text[4:6]}-{date_text[6:]}"
        records.append(f"{date_text},{quote_id},{value}")
    csv_path.write_text("#date,quote,value\n" + "\n".join(records) + "\n", encoding="utf-8")
    csv_request = replace(request, market_data_file=csv_path)
    comma_delimited = load_market_snapshot(csv_request)
    assert comma_delimited.quote_values == whitespace.quote_values
    assert comma_delimited.curve_quotes == whitespace.curve_quotes
