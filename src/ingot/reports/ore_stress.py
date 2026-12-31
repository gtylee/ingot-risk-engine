"""Native ORE formatting for stress value and market-state reports."""
from __future__ import annotations

import csv
from datetime import date
from io import StringIO
from math import isclose
from typing import Mapping, Sequence


def render_stress_valuations(
    scenarios: Sequence[tuple[str, Mapping[str, float]]], *, precision: int, threshold: float,
) -> str:
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("#TradeId", "ScenarioLabel", "Base NPV", "Scenario NPV", "Sensitivity"))
    base = scenarios[0][1]
    for trade in sorted(base):
        before = base[trade]
        for label, values in scenarios:
            after = values[trade]
            pnl = after - before
            if abs(pnl) > threshold or isclose(pnl, threshold, rel_tol=9.33e-15, abs_tol=0.0):
                writer.writerow((trade, label, *(f"{v:.{precision}f}" for v in (before, after, pnl))))
    return buffer.getvalue()


def render_stress_market(
    asof: date, scenarios: Sequence[tuple[str, Mapping[str, float]]],
) -> str:
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    columns = tuple(scenarios[0][1])
    writer.writerow(("#Date", "Scenario", "Numeraire", *columns))
    for label, state in scenarios:
        writer.writerow((asof.isoformat(), label, "1.00000000", *(f"{state[c]:.8f}" for c in columns)))
    return buffer.getvalue()


def render_stress_par_rates(rows: Sequence[tuple[str, str, float, float]]) -> str:
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("#Scenario", "ParKey", "BaseParRate", "ScenarioParRate"))
    for scenario, key, base, stress in rows:
        writer.writerow((scenario, key, f"{base:.12f}", f"{stress:.12f}"))
    return buffer.getvalue()
