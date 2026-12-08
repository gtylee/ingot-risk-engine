"""Frozen ORE-style inflation rate grids and direct rate-node scenarios."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite

import QuantLib as ql

from ingot.market.inflation import InflationCurve


@dataclass(frozen=True, slots=True)
class InflationRiskGrid:
    """Scenario curve nodes, excluding the base node tied to the first rate."""

    curve: InflationCurve
    tenors: tuple[str, ...]
    quote_dates: tuple[date, ...]

    def __post_init__(self):
        if (not self.tenors or len(self.tenors) + 1 != len(self.curve.knots)
                or len(self.quote_dates) != len(self.tenors)
                or len(set(self.tenors)) != len(self.tenors)
                or any(d <= self.curve.asof for d in self.quote_dates)
                or any(a >= b for a, b in zip(self.quote_dates, self.quote_dates[1:]))
                or self.curve.knots[0][1] != self.curve.knots[1][1]):
            raise ValueError("inflation risk grid requires an aligned first-rate base and ordered tenors")

    @property
    def rates(self):
        return tuple(v for _, v in self.curve.knots[1:])

    def bump(self, tenor: str, shift: float) -> InflationCurve:
        """Absolute shift of one aligned unseasonalised annual rate in decimal units."""
        if tenor not in self.tenors or not isfinite(shift):
            raise ValueError("invalid inflation node or shift")
        position = self.tenors.index(tenor) + 1
        rows = list(self.curve.knots)
        day, rate = rows[position]
        rows[position] = day, rate + shift
        if position == 1:
            rows[0] = rows[0][0], rate + shift
        return replace(self.curve, knots=tuple(rows))


def sample_inflation_risk_grid(
    curve: InflationCurve, tenors: tuple[str, ...], quote_dates: tuple[date, ...], *, aligned: bool = True,
) -> InflationRiskGrid:
    """Rebuild an ORE ScenarioSimMarket-style curve at configured tenor dates.

    ORE samples a zero rate at asof + tenor with the source observation lag,
    removes seasonality and reattaches it to the sampled curve. With an
    explicitly detached raw-rate curve this is exactly sampling the same
    underlying rate without seasonality. YY annual same-month factors cancel.
    The aligned first tenor rate is repeated at the base month.
    """
    if len(tenors) != len(quote_dates) or not tenors:
        raise ValueError("inflation risk grid requires one date per tenor")
    dates = [ql.Date.from_date(d) for d in quote_dates]
    qasof = ql.Date.from_date(curve.asof)
    lag = ql.Period(curve.observation_lag)
    date0 = qasof - lag
    raw = curve.to_quantlib(include_seasonality=False)
    knots = []
    for quote_date, tenor in zip(dates, tenors):
        # ORE constructs times from (asof-lag)+tenor; aligned pillars
        # are expressed as day offsets from asof, not calendar periods.
        obs_date = ql.inflationPeriod(date0 + ((quote_date - qasof) if aligned else ql.Period(tenor)), ql.Monthly)[0]
        raw_fixing = ql.inflationPeriod(quote_date - lag, ql.Monthly)[0]
        if curve.kind == "ZC":
            rate = float(raw.zeroRate(raw_fixing, ql.Period(0, ql.Days)))
        else:
            rate = float(raw.yoyRate(raw_fixing, ql.Period(0, ql.Days)))
        knots.append((obs_date.to_date(), rate))
    scenario = replace(curve, knots=((curve.base_date, knots[0][1]), *knots),
                       extrapolate=True, provenance=curve.source_identity + ":scenario-grid")
    return InflationRiskGrid(scenario, tenors, quote_dates)
