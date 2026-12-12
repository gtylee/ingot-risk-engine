"""The source report may bind a reciprocal view without rewriting a physical trade."""
from dataclasses import replace
from datetime import date

import pytest
import QuantLib as ql

from ingot.adapters.report_inputs.exposure_fx_market import _evaluations
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError
from ingot.adapters.report_inputs.fx_forward_additional_results import (
    populate_fx_forward_additional_results,
)
from ingot.domain import FXForward, RunRequest, ValuationContext
from ingot.market_types import BuiltMarket
from ingot.pricing import price

ASOF = date(2020, 2, 10)
MATURITY = date(2021, 3, 7)
SOURCE = ("EUR", "USD")


def _convention(identifier, source, target, *, spot_days):
    return f"""<FX><Id>{identifier}</Id><SourceCurrency>{source}</SourceCurrency>
        <TargetCurrency>{target}</TargetCurrency><SpotDays>{spot_days}</SpotDays>
        <AdvanceCalendar>TARGET,US</AdvanceCalendar><PointsFactor>10000</PointsFactor>
        <SpotRelative>true</SpotRelative></FX>"""


def _source(tmp_path, *, maturity=MATURITY, spot_days=0, reverse_days=None,
            payment_date=None, rate=1.25, conflicting_reverse=None):
    conventions = tmp_path / "conventions.xml"
    entries = [_convention("FX-GENERIC-EUR-USD", "EUR", "USD", spot_days=spot_days)]
    if reverse_days is not None:
        entries.append(_convention(
            "FX-GENERIC-USD-EUR", "USD", "EUR", spot_days=reverse_days))
    conventions.write_text(f"<Conventions>{''.join(entries)}</Conventions>")
    long = FXForward("long", "cpty", "net", maturity, "EUR", 100., "USD", 125.)
    short = FXForward("short", "cpty", "net", maturity, "USD", 125., "EUR", 100.,
                      payment_date=payment_date)
    context = ValuationContext(ASOF, "EUR")
    ql_asof = ql.Date.from_date(ASOF)
    curves = {ccy: ql.FlatForward(ql_asof, 0.0, ql.Actual365Fixed()) for ccy in SOURCE}
    spots = {SOURCE: rate}
    if conflicting_reverse is not None:
        spots[SOURCE[::-1]] = conflicting_reverse
    market = BuiltMarket(ASOF, "EUR", curves, {}, spots, {}, {})
    request = RunRequest(
        context, (long, short), tmp_path, tmp_path, tmp_path / "market.txt", None,
        tmp_path / "curveconfig.xml", conventions, tmp_path / "todaysmarket.xml",
        "default", {},
    )
    return request, market


def test_bound_inverse_keeps_signed_flows_local_npv_and_near_zero(tmp_path):
    request, market = _source(tmp_path)
    long, short = request.portfolio
    for amount in (125.0 - 1e-9, 125., 125.0 + 1e-9):
        legs = (replace(long, sold_amount=amount), replace(short, bought_amount=amount))
        controls = replace(request, portfolio=legs)
        evaluated = _evaluations(controls, market, reciprocal_source_pair=SOURCE)
        a, b = price(request.context, legs, evaluated, market).valuations
        assert a.npv_base == -b.npv_base
        assert a.npv_currency == "USD" and b.npv_currency == "EUR"
        assert (a.npv_base == 0.0) == (amount == 125.0)
        assert a.maturity == b.maturity == date(2021, 3, 8)
        report = populate_fx_forward_additional_results(
            legs[1], evaluated[1], market, reciprocal_source_pair=SOURCE)
        result = report.instrument_results
        assert result["fxSpot"] == result["fairForwardRate"] == 0.8
        assert result["currency[1]"] == "EUR" and result["currency[2]"] == "USD"
        assert [(flow.amount, flow.currency) for flow in result["cashFlowResults"]] == [
            (amount, "USD"), (-100., "EUR")]
        assert tuple(market.fx_spots_asof) == (SOURCE,)  # no fabricated reciprocal quote


def test_same_day_already_paid_has_original_native_event_schema(tmp_path):
    request, market = _source(tmp_path, maturity=ASOF)
    _, short = request.portfolio
    _, evaluation = _evaluations(request, market, reciprocal_source_pair=SOURCE)
    receipts = tuple((name, str(i) * 64) for i, name in enumerate(
        ("curveconfig", "conventions", "market", "ore_fx", "portfolio", "pricingengine")))
    report = populate_fx_forward_additional_results(
        short, evaluation, market, reciprocal_source_pair=SOURCE, source_sha256=receipts)
    assert evaluation.maturity == ASOF
    assert evaluation.notional == short.sold_amount and evaluation.notional_currency == "EUR"
    assert set(report.instrument_results) == {"currency[1]", "currency[2]", "fairForwardRate"}


@pytest.mark.parametrize("kwargs,match", [
    ({"reverse_days": 2}, "same Following convention"),
    ({"spot_days": 2}, "requires zero SpotDays in both source directions"),
    ({"maturity": ASOF, "spot_days": 2}, "reached but unpaid"),
    ({"maturity": date(2020, 2, 7)}, "requires a regular value date"),
    ({"payment_date": date(2021, 3, 10)}, "without a payment override"),
    ({"conflicting_reverse": 0.81}, "direct and inverse FX spots disagree"),
])
def test_other_quote_and_lifecycle_modes_are_not_inferred(tmp_path, kwargs, match):
    request, market = _source(tmp_path, **kwargs)
    with pytest.raises(ValueError, match=match):
        _evaluations(replace(request, portfolio=(request.portfolio[-1],)), market,
                     reciprocal_source_pair=SOURCE)


def test_preexisting_direct_only_behavior_remains_without_source_binding(tmp_path):
    request, market = _source(tmp_path)
    with pytest.raises(ExposureFxAdditionalResultsError, match="proven reciprocal"):
        _evaluations(request, market)


def test_shared_lag_guard_does_not_change_the_direct_route(tmp_path):
    request, market = _source(tmp_path, spot_days=2)
    direct = replace(request, portfolio=(request.portfolio[0],))
    (evaluation,) = _evaluations(direct, market)
    assert evaluation.maturity == date(2021, 3, 9)
