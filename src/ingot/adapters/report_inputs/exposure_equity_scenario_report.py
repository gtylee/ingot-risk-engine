"""Native scenario labels and eight-decimal serialization of the exact mixed grid."""
from __future__ import annotations

import numpy as np

from ingot.reports.chunks import ReportChunks, csv_chunks


def _read_only(values):
    values = np.asarray(values, dtype=float)
    return np.frombuffer(values.tobytes(), dtype=float).reshape(values.shape)


def stream_equity_scenario_report(source, equity_paths):
    run = source.calibrated_run
    market = run.pricing_market
    paths = run.generated_paths.scenarios
    dates = paths.grid.calendar_dates
    times = paths.grid.model_times
    currencies = tuple(sorted(market.discount_curves))
    currency = equity_paths.market.currency
    name = equity_paths.market.underlying_id
    forecast = equity_paths.forecast
    alias = forecast.source_reference.rsplit("/", 1)[-1]
    spot_pairs = tuple(sorted(paths.fx_spots))
    columns = ("#Date", "Scenario", "Numeraire")
    blocks = [_read_only(paths.numeraires[paths.measure_currency])]
    for code in currencies:
        values = _read_only(np.stack([
            market.moving_curve_discount_nodes(code, day)[:, 1:] for day in dates]))
        columns += tuple(f"DiscountCurve/{code}/{j}" for j in range(values.shape[-1]))
        blocks.extend(values[:, :, j] for j in range(values.shape[-1]))
    values = _read_only(np.stack([
        equity_paths.moving_curves.nodes(currency, row, day, times[row], curve=forecast)[:, 1:]
        for row, day in enumerate(dates)]))
    columns += tuple(f"YieldCurve/{alias}/{j}" for j in range(values.shape[-1]))
    blocks.extend(values[:, :, j] for j in range(values.shape[-1]))
    for pair in spot_pairs:
        columns += (f"FXSpot/{pair}/0",)
        blocks.append(_read_only(paths.fx_spots[pair]))
    columns += (f"EquitySpot/{name}/0",)
    blocks.append(equity_paths.market.equity_spot.array)
    path_count = len(paths.path_ids)

    def rows():
        yield columns
        for j in range(path_count):
            for row, day in enumerate(dates[1:], start=1):
                yield (day.isoformat(), str(j + 1), *(f"{block[row,j]:.8f}" for block in blocks))

    return ReportChunks(lambda: csv_chunks(rows()))
