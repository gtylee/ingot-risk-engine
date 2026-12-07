"""Exact path-grid and model-clock coordinates for LGM market views."""
from __future__ import annotations

from datetime import date

from ingot.conventions.daycounts import year_fraction
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.paths import ScenarioPaths


class LgmMarketClock:
    """Resolve exact scenario rows and date coordinates without interpolating states."""

    def __init__(self, paths: ScenarioPaths, spec: CrossAssetLgmSpec) -> None:
        self.paths = paths
        self.spec = spec

    @property
    def process_clock(self) -> str:
        return self.paths.grid.model_clock

    def process_time(self, value_date: date) -> float:
        """Return the exact native process coordinate for a grid date."""
        try:
            return self.paths.grid.model_times[
                self.paths.grid.calendar_dates.index(value_date)]
        except ValueError as exc:
            raise ValueError(
                f"valuation date is not on the exact LGM scenario grid: {value_date}") from exc

    def model_time(self, currency: str, value_date: date) -> float:
        """Return a separate parameter/model-clock year fraction for diagnostics."""
        code = currency.upper()
        try:
            params = dict(self.spec.rate_params)[code]
        except KeyError as exc:
            raise ValueError(f"no configured LGM model for {code}") from exc
        if value_date < params.model_reference_date:
            raise ValueError("model-clock date precedes the selected model reference date")
        return year_fraction(params.model_day_counter, params.model_reference_date, value_date)

    def process_time_at(self, value_date: date) -> float:
        """Resolve a date coordinate analytically on the source process clock."""
        reference = self.paths.identity.clock_reference_date
        if value_date < reference:
            raise ValueError("process-clock date precedes the selected scenario reference date")
        return year_fraction(self.process_clock, reference, value_date)

    def coordinates(self, currency: str, valuation_date: date,
                    maturity_date: date) -> tuple[int, float, float]:
        code = currency.upper()
        if code not in self.spec.currencies:
            raise ValueError(f"no LGM rate factor for {code}")
        dates = self.paths.grid.calendar_dates
        try:
            row = dates.index(valuation_date)
        except ValueError as exc:
            raise ValueError(
                "conditional valuation date must be on the exact scenario grid") from exc
        if maturity_date < valuation_date:
            raise ValueError("conditional maturity must not precede valuation date")
        time = self.paths.grid.model_times[row]
        if maturity_date in dates:
            maturity = self.paths.grid.model_times[dates.index(maturity_date)]
        else:
            maturity = time + year_fraction(
                self.process_clock, valuation_date, maturity_date)
        return row, time, maturity


__all__ = ["LgmMarketClock"]
