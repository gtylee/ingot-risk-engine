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
        self._rows = {day: row for row, day in enumerate(paths.grid.calendar_dates)}
        # Only pure clock/date pairs within this scenario view.
        self._fractions: dict[tuple[str, date, date], float] = {}
        self._params = dict(spec.rate_params)

    @property
    def process_clock(self) -> str:
        return self.paths.grid.model_clock

    def row(self, value_date: date) -> int:
        """Exact indexed scenario row; never interpolate."""
        try:
            return self._rows[value_date]
        except KeyError as exc:
            raise ValueError("valuation date is not on the exact LGM scenario grid") from exc

    def process_time(self, value_date: date) -> float:
        """Return the exact native process coordinate for a grid date."""
        try:
            return self.paths.grid.model_times[
                self._rows[value_date]]
        except KeyError as exc:
            raise ValueError(
                f"valuation date is not on the exact LGM scenario grid: {value_date}") from exc

    def model_time(self, currency: str, value_date: date) -> float:
        """Return a separate parameter/model-clock year fraction for diagnostics."""
        code = currency.upper()
        try:
            params = self._params[code]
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
        try:
            row = self._rows[valuation_date]
        except KeyError as exc:
            raise ValueError(
                "conditional valuation date must be on the exact scenario grid") from exc
        if maturity_date < valuation_date:
            raise ValueError("conditional maturity must not precede valuation date")
        time = self.paths.grid.model_times[row]
        if maturity_date in self._rows:
            maturity = self.paths.grid.model_times[self._rows[maturity_date]]
        else:
            key = self.process_clock, valuation_date, maturity_date
            fraction = self._fractions.get(key)
            if fraction is None:
                fraction = year_fraction(*key)
                if len(self._fractions) < 8192:
                    self._fractions[key] = fraction
            maturity = time + fraction
        return row, time, maturity


__all__ = ["LgmMarketClock"]
