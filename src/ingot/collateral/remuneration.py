"""Pathwise fixing observations used to remunerate collateral accounts."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date
import math

from ingot.scenario_identity import ScenarioIdentity
from ._validation import _matrix, _ordered_dates, _validate_identity_currency


@dataclass(frozen=True, slots=True)
class PathwiseFixingLedger:
    """Configured index fixings observed at scenario updates, in ``[update,path]`` order.

    ``update_dates`` are exact model event dates. Each row stores the index
    fixing resolved at that update, its contractual overnight accrual period,
    and one rate per path. Collateral calls between updates use the next row,
    with the final row held after the last update, matching ORE's flat-forward
    expansion of the collateral-index series.
    """

    index_name: str
    currency: str
    index_day_counter: str
    projection_curve_reference: str
    update_dates: tuple[date, ...]
    fixing_dates: tuple[date, ...]
    value_dates: tuple[date, ...]
    maturity_dates: tuple[date, ...]
    accruals: tuple[float, ...]
    rates: tuple[tuple[float, ...], ...]
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity
    source_id: str

    def __post_init__(self) -> None:
        index = self.index_name.strip().upper() if isinstance(self.index_name, str) else ""
        if not index or not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("pathwise remuneration requires an index and ScenarioIdentity")
        code = self.currency.upper() if isinstance(self.currency, str) else ""
        _validate_identity_currency(self.identity, code)
        day_counter = self.index_day_counter.strip() if isinstance(self.index_day_counter, str) else ""
        curve_reference = (self.projection_curve_reference.strip()
                           if isinstance(self.projection_curve_reference, str) else "")
        updates = _ordered_dates(self.update_dates, "remuneration update dates")
        fixing = tuple(self.fixing_dates)
        if (not fixing or any(type(value) is not date for value in fixing)
                or any(first > second for first, second in zip(fixing, fixing[1:]))):
            raise ValueError("remuneration fixing dates must be ordered date values")
        values = tuple(self.value_dates)
        maturities = tuple(self.maturity_dates)
        accruals = tuple(float(value) for value in self.accruals)
        paths = tuple(self.path_ids)
        source_id = self.source_id.strip() if isinstance(self.source_id, str) else ""
        if (not day_counter or not curve_reference
                or updates[0] != self.identity.clock_reference_date
                or paths != self.identity.path_ids or not source_id):
            raise ValueError("pathwise remuneration source identity and axes are incomplete")
        n = len(updates)
        if (len(fixing) != n or len(values) != n or len(maturities) != n
                or len(accruals) != n or any(type(value) is not date for value in values + maturities)):
            raise ValueError("pathwise fixing periods must match the update-date axis")
        if any(f < u or v < f or m <= v or not math.isfinite(a) or a <= 0
               for u, f, v, m, a in zip(updates, fixing, values, maturities, accruals)):
            raise ValueError("pathwise fixing dates or accrual periods are invalid")
        matrix = _matrix(self.rates, n, len(paths), "pathwise remuneration rates")
        if any(rate <= -365.0 for row in matrix for rate in row):
            raise ValueError("pathwise remuneration rates must exceed -365")
        object.__setattr__(self, "index_name", index)
        object.__setattr__(self, "currency", code)
        object.__setattr__(self, "index_day_counter", day_counter)
        object.__setattr__(self, "projection_curve_reference", curve_reference)
        object.__setattr__(self, "update_dates", updates)
        object.__setattr__(self, "fixing_dates", fixing)
        object.__setattr__(self, "value_dates", values)
        object.__setattr__(self, "maturity_dates", maturities)
        object.__setattr__(self, "accruals", accruals)
        object.__setattr__(self, "rates", matrix)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "source_id", source_id)

    def rates_for_event(self, event_date: date) -> tuple[float, ...]:
        """Return the next source update's rate vector for a collateral event."""
        if type(event_date) is not date or event_date < self.update_dates[0]:
            raise ValueError("collateral event precedes the pathwise fixing ledger")
        row = min(bisect_left(self.update_dates, event_date), len(self.update_dates) - 1)
        return self.rates[row]


__all__ = ["PathwiseFixingLedger"]
