"""ORE-format trade and netting-set exposure row contracts."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite, modf
from typing import Mapping, Sequence

import QuantLib as ql
import numpy as np

from ingot.conventions.daycounts import year_fraction
from ingot.exposure.kernels import DeflatedExposureProfiles, ExposureProfiles
from ingot.errors import UnsupportedInputError
from ingot.reports.schema import csv_report, currency, day, format_number, name, number


TRADE_FIELDS = ("EPE", "ENE", "AllocatedEPE", "AllocatedENE", "PFE", "BaselEE", "BaselEEE",
                "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE")
NET_FIELDS = ("EPE", "ENE", "PFE", "ExpectedCollateral", "BaselEE", "BaselEEE",
              "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE")

# ExposureCalculator and ReportWriter use this convention independently of
# the simulation/model clock that identifies the input exposure paths.
_REPORT_CLOCK = "ACT/ACT(ISDA)"


@dataclass(frozen=True, slots=True)
class ExposureRow:
    key: str
    date: date
    time: float
    currency: str
    values: Mapping[str, float]


def _render(asof: date, maturity: date, reporting_currency: str, rows: Sequence[ExposureRow],
            fields: tuple[str, ...], key_column: str) -> str:
    day(asof)
    if day(maturity) < asof:
        raise ValueError("maturity precedes asof")
    reporting_currency = currency(reporting_currency)
    if not rows:
        raise ValueError("exposure report needs computed rows")
    output: list[tuple[str, ...]] = []
    grouped: dict[str, list[ExposureRow]] = {}
    for row in rows:
        if not isinstance(row, ExposureRow) or currency(row.currency) != reporting_currency:
            raise ValueError("exposure row currency does not match report currency")
        key = name(row.key, key_column)
        if day(row.date) < asof or row.date > maturity or set(row.values) != set(fields):
            raise ValueError("exposure date or metric set is outside schema")
        time = number(row.time, "exposure time", nonnegative=True)
        if (row.date == asof) != (time == 0.0):
            raise ValueError("t0 must have asof date and zero time")
        grouped.setdefault(key, []).append(row)
        values = []
        for field in fields:
            value = number(row.values[field], field, nonnegative=field not in {"ExpectedCollateral", "AllocatedEPE", "AllocatedENE"})
            if key_column == "TradeId" and field == "PFE":
                # ORE's CSVFileReport applies QuantLib ClosestRounding at
                # precision zero. Split at the integer to avoid pre-rounding
                # a float just below the midpoint (as value + 0.5 can do).
                fraction, whole = modf(value)
                values.append(str(int(whole) + (fraction >= 0.5)))
            else:
                precision = 2 if key_column == "NettingSet" or field.startswith("TimeWeighted") else 0
                values.append(format_number(value, precision))
        output.append((key, row.date.isoformat(), format_number(time, 6), *values))
    for key, group in grouped.items():
        if group[0].date != asof or any(b.date <= a.date or b.time <= a.time for a, b in zip(group, group[1:])):
            raise ValueError(f"{key} needs one t0 row followed by increasing dates and times")
    return csv_report((key_column, "Date", "Time", *fields), output)


def render_trade_exposure(asof: date, maturity: date, currency_code: str,
                          rows: Sequence[ExposureRow]) -> str:
    return _render(asof, maturity, currency_code, rows, TRADE_FIELDS, "TradeId")


def render_netting_exposure(asof: date, maturity: date, currency_code: str,
                            rows: Sequence[ExposureRow]) -> str:
    return _render(asof, maturity, currency_code, rows, NET_FIELDS, "NettingSet")



def native_float_exposure_profile(profile: DeflatedExposureProfiles) -> DeflatedExposureProfiles:
    """ORE's published float cube stores EPE/ENE, not PFE or Basel averages."""
    return replace(profile, epe=tuple(float(np.float32(v)) for v in profile.epe),
                   ene=tuple(float(np.float32(v)) for v in profile.ene))


def _rows_from_profile(
    profile: ExposureProfiles | DeflatedExposureProfiles,
    *,
    discount_factors: Sequence[float],
    discount_reference: str,
    contract_maturity: date,
    key: str,
    netting: bool,
    expected_collateral: Sequence[float] | None = None,
) -> tuple[tuple[ExposureRow, ...], tuple[float, float]]:
    """Build ORE exposure rows and maturity-bounded one-year Basel summary.

    All report times and integration weights use Actual/Actual (ISDA), even
    when the scenario model clock differs. The scalar summary retains the
    last eligible future observation, not a zero post-maturity report row.
    """
    dates = profile.dates
    if (not dates or dates[0] > contract_maturity
            or len(discount_factors) != len(dates)
            or not discount_reference):
        raise UnsupportedInputError("exposure report inputs have incompatible date axes")
    if netting and (expected_collateral is None or len(expected_collateral) != len(dates)):
        raise UnsupportedInputError("netting exposure rows require an explicit collateral axis")
    if not netting and expected_collateral is not None:
        raise UnsupportedInputError("trade exposure rows cannot carry netting collateral")
    asof = dates[0]
    try:
        times = tuple(0.0 if value == asof else year_fraction(
            _REPORT_CLOCK, asof, value) for value in dates)
    except ValueError as exc:
        raise UnsupportedInputError("invalid Actual/Actual (ISDA) exposure report grid") from exc
    if times[0] != 0.0:
        raise UnsupportedInputError("exposure grid must start at t0")
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    cutoff = ql.WeekendsOnly().adjust(
        ql_asof + ql.Period(1, ql.Years) + ql.Period(4, ql.Days), ql.Following)
    cutoff_date = date(cutoff.year(), cutoff.month(), cutoff.dayOfMonth())
    rows: list[ExposureRow] = []
    running_epe = running_eepe = running_max = 0.0
    # ORE initializes scalar Basel summaries to zero if no future observation
    # is on or before both the contract maturity and reporting cutoff.
    summary = (0.0, 0.0)
    for index, observation_date in enumerate(dates):
        discount = float(discount_factors[index])
        if not isfinite(discount) or discount <= 0.0:
            raise UnsupportedInputError("exposure discount factor must be positive and finite")
        basel_ee = profile.epe[index] / discount
        running_max = max(running_max, basel_ee)
        if index == 0:
            time_epe = time_eepe = basel_ee
        elif observation_date <= contract_maturity:
            dt = times[index] - times[index - 1]
            running_epe += basel_ee * dt
            running_eepe += running_max * dt
            time_epe = running_epe / times[index]
            time_eepe = running_eepe / times[index]
            if observation_date <= cutoff_date:
                summary = (time_epe, time_eepe)
        else:
            time_epe = time_eepe = 0.0
        if netting:
            collateral = float(expected_collateral[index])
            values = {
                "EPE": profile.epe[index], "ENE": profile.ene[index], "PFE": profile.pfe[index],
                "ExpectedCollateral": collateral, "BaselEE": basel_ee, "BaselEEE": running_max,
                "TimeWeightedBaselEPE": time_epe, "TimeWeightedBaselEEPE": time_eepe,
            }
        else:
            values = {
                "EPE": profile.epe[index], "ENE": profile.ene[index],
                "AllocatedEPE": profile.epe[index], "AllocatedENE": profile.ene[index],
                "PFE": profile.pfe[index], "BaselEE": basel_ee, "BaselEEE": running_max,
                "TimeWeightedBaselEPE": time_epe, "TimeWeightedBaselEEPE": time_eepe,
            }
        rows.append(ExposureRow(key, observation_date, times[index], profile.currency, values))
    return tuple(rows), summary


def rows_from_raw_profile(
    profile: ExposureProfiles,
    *,
    discount_factors: Sequence[float],
    discount_reference: str,
    contract_maturity: date,
    key: str,
    netting: bool,
    expected_collateral: Sequence[float] | None = None,
) -> tuple[tuple[ExposureRow, ...], tuple[float, float]]:
    """Build ORE exposure rows from raw, pre-numeraire marks."""
    if not isinstance(profile, ExposureProfiles):
        raise TypeError("raw ORE exposure report inputs require ExposureProfiles")
    return _rows_from_profile(
        profile, discount_factors=discount_factors,
        discount_reference=discount_reference, contract_maturity=contract_maturity,
        key=key, netting=netting, expected_collateral=expected_collateral)


def rows_from_deflated_profile(
    profile: DeflatedExposureProfiles,
    *,
    discount_factors: Sequence[float],
    discount_reference: str,
    contract_maturity: date,
    key: str,
    netting: bool,
    expected_collateral: Sequence[float] | None = None,
) -> tuple[tuple[ExposureRow, ...], tuple[float, float]]:
    """Build report rows from explicitly numeraire-deflated profiles."""
    if not isinstance(profile, DeflatedExposureProfiles):
        raise TypeError("deflated exposure report inputs require DeflatedExposureProfiles")
    return _rows_from_profile(
        profile, discount_factors=discount_factors,
        discount_reference=discount_reference, contract_maturity=contract_maturity,
        key=key, netting=netting, expected_collateral=expected_collateral)
