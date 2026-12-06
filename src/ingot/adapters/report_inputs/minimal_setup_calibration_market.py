"""Source-bound MinimalSetup curve metadata sampled for ORE reports."""
from __future__ import annotations

from datetime import date

import QuantLib as ql

from ingot.adapters.minimal_setup_market import MinimalSetupEurClosure
from ingot.reports.market_calibration import YieldCalibration
from ingot.reports.schema import currency, day, number


def discount_calibration_from_built_market(
    source: MinimalSetupEurClosure, currency_code: str,
    *,
    report_pillar_dates: tuple[date, ...] | None = None,
) -> YieldCalibration:
    """Sample an EUR direct-zero curve from its original verified source closure.

    A detached BuiltMarket or MarketSnapshot is insufficient evidence: the
    quote snapshot, selected curve, source hashes, and independent direct-zero
    repricing must all come from one `MinimalSetupEurClosure`.
    """
    if not isinstance(source, MinimalSetupEurClosure):
        raise ValueError("calibration source must be an actual MinimalSetup EUR raw closure")
    code = currency(currency_code)
    if code != "EUR":
        raise ValueError("this source-bound calibration adapter only accepts the EUR closure")
    market, snapshot = source.market, source.snapshot
    provenance = market.provenance.get("discount:EUR")
    curve = market.discount_curves.get("EUR")
    if curve is None or provenance is None or not provenance.get("curve_id"):
        raise ValueError("required built discount curve or source provenance is missing")
    source_hashes = dict(source.source_hashes)
    snapshot_hashes = dict(snapshot.source_sha256)
    source_file_keys = {
        "curve_config_file": "curveconfig.xml",
        "conventions_file": "conventions.xml",
        "market_config_file": "todaysmarket.xml",
        "market_data_file": "market_20160205_flat.txt",
    }
    if (provenance.get("curve_id") != "EUR1D"
            or provenance.get("source_sha256") != snapshot_hashes
            or any(not snapshot_hashes.get(key)
                   or source_hashes.get(filename) != snapshot_hashes[key]
                   for key, filename in source_file_keys.items())
            or snapshot.asof != market.asof or snapshot.asof != source.snapshot.asof):
        raise ValueError("EUR curve, raw snapshot, and source-file provenance are not bound")
    expected_labels = tuple(provenance.get("quote_ids", ()))
    selected_role = snapshot.selected_market_role
    if (not expected_labels or selected_role is None
            or provenance.get("recipe") != "direct-zero"
            or provenance.get("market_role") != selected_role.role
            or provenance.get("requested_configuration") != selected_role.requested_configuration
            or provenance.get("selected_configuration") != source.resolved_configuration
            or provenance.get("object_reference") != "Yield/EUR/EUR1D"
            or provenance.get("curve_currency") != "EUR"):
        raise ValueError("EUR report adapter supports only the pinned source direct-zero recipe")
    curve_id = str(provenance["curve_id"]).rsplit("/", 1)[-1]
    curve_quotes = tuple(snapshot.curve_quotes.get(curve_id, ()))
    if (not curve_quotes or {key for key, _ in curve_quotes} != set(expected_labels)
            or len(curve_quotes) != len(expected_labels)):
        raise ValueError("selected raw snapshot quotes do not match curve provenance")
    for key, value in curve_quotes:
        number(value, "selected raw snapshot quote")
        if key not in snapshot.quote_values or abs(snapshot.quote_values[key] - value) > 1e-14:
            raise ValueError("curve quote differs from selected raw snapshot value")
    quote_id = f"ZERO/RATE/EUR/{curve_id}/A360/1Y"
    if len(curve_quotes) != 1 or curve_quotes[0][0] != quote_id:
        raise ValueError("EUR direct-zero report quote does not match its source curve")
    anchor = ql.Date(snapshot.asof.day, snapshot.asof.month, snapshot.asof.year)
    calendar = ql.TARGET()
    spot = calendar.advance(anchor, 2, ql.Days, ql.Following)
    maturity = calendar.advance(spot, ql.Period(1, ql.Years), ql.Following, False)
    accrual = ql.Actual360().yearFraction(anchor, maturity)
    implied = (1.0 / float(curve.discount(maturity, True)) - 1.0) / accrual
    residual = dict(source.quote_residuals).get(quote_id)
    selected_rate = float(snapshot.quote_values[quote_id])
    if (residual is None or abs(implied - selected_rate) > 1e-10
            or abs((implied - selected_rate) - residual) > 1e-12):
        raise ValueError("selected EUR raw quote does not independently reprice on the built curve")
    asof = anchor
    if report_pillar_dates is None:
        periods = (ql.Period(1, ql.Weeks), ql.Period(2, ql.Weeks),
                   ql.Period(3, ql.Months), ql.Period(6, ql.Months),
                   ql.Period(9, ql.Months), ql.Period(1, ql.Years),
                   ql.Period(2, ql.Years), ql.Period(3, ql.Years),
                   ql.Period(5, ql.Years), ql.Period(7, ql.Years),
                   ql.Period(10, ql.Years), ql.Period(15, ql.Years),
                   ql.Period(20, ql.Years), ql.Period(30, ql.Years))
        qdates = tuple(asof + period for period in periods)
    else:
        dates = tuple(report_pillar_dates)
        if not dates or any(day(d) <= market.asof for d in dates) or any(
                b <= a for a, b in zip(dates, dates[1:])):
            raise ValueError("configured ORE report pillar dates must increase after as-of")
        qdates = tuple(ql.Date(d.day, d.month, d.year) for d in dates)
    dates = tuple(date(qd.year(), int(qd.month()), qd.dayOfMonth()) for qd in qdates)
    times = tuple(float(curve.timeFromReference(qd)) for qd in qdates)
    zero_rates = tuple(float(curve.zeroRate(qd, curve.dayCounter(), ql.Continuous).rate())
                       for qd in qdates)
    return YieldCalibration(
        curve_id, code,
        curve.dayCounter().name(), dates, times, zero_rates,
        tuple(float(curve.discount(qd)) for qd in qdates), (),
    )
