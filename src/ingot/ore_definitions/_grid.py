"""Internal simulation XML reader helpers."""
from __future__ import annotations

from datetime import date, datetime
from math import isfinite
import re
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.ore_definitions.types import CloseOutGrid, GridInput, PeriodSpec, ResolvedDateGrid
from ingot.ore_definitions._xml_common import SimulationXmlError, parse_period, _children, _one, _text, _check_children, _parse_bool


def _ql_period(period: PeriodSpec) -> ql.Period:
    unit = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[period.unit]
    return ql.Period(period.amount, unit)


def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _py_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _calendar(name: str) -> ql.Calendar:
    # ORE permits joined calendars such as TARGET,UK and
    # JoinBusinessDays(TARGET,UK). Its default is JoinHolidays.
    if any(delimiter in name for delimiter in ",()"):
        tokens = [part.strip() for part in re.split(r"[,()]", name) if part.strip()]
        joint_rule = ql.JoinBusinessDays if "JoinBusinessDays" in tokens else ql.JoinHolidays
        tokens = [part for part in tokens if part not in {"JoinBusinessDays", "JoinHolidays"}]
        if len(tokens) < 2:
            raise SimulationXmlError(f"invalid joint calendar {name!r}")
        calendars = [_calendar(part) for part in tokens]
        combined = calendars[0]
        for other in calendars[1:]:
            combined = ql.JointCalendar(combined, other, joint_rule)
        return combined
    key = re.sub(r"[^A-Z0-9]", "", name.upper())
    try:
        if key in {"TARGET", "TGT"}:
            return ql.TARGET()
        if key in {"NULL", "NULLCALENDAR"}:
            return ql.NullCalendar()
        if key in {"WEEKENDSONLY", "WEEKENDS"}:
            return ql.WeekendsOnly()
        if key in {"UK", "UKSET", "UKSETTLEMENT", "UNITEDKINGDOM", "UNITEDKINGDOMSETTLEMENT"}:
            return ql.UnitedKingdom(ql.UnitedKingdom.Settlement)
        if key in {
            "US", "USSET", "USSETTLEMENT", "USFED", "USGOV", "USNERC",
            "USNYSE", "USSOFR", "UNITEDSTATES", "UNITEDSTATESSETTLEMENT",
        }:
            market = {
                "USFED": ql.UnitedStates.FederalReserve,
                "USGOV": ql.UnitedStates.GovernmentBond,
                "USNERC": ql.UnitedStates.NERC,
                "USNYSE": ql.UnitedStates.NYSE,
                "USSOFR": ql.UnitedStates.SOFR,
            }.get(key, ql.UnitedStates.Settlement)
            return ql.UnitedStates(market)
        if key in {"GERMANY", "GERMANSETTLEMENT"}:
            return ql.Germany(ql.Germany.Settlement)
        if key in {"SWITZERLAND", "CHE", "CHF"}:
            return ql.Switzerland()
        if key == "FRANCE":
            return ql.France()
        if key == "JAPAN":
            return ql.Japan()
    except (AttributeError, TypeError) as exc:
        raise SimulationXmlError(f"unsupported calendar {name!r}") from exc
    raise SimulationXmlError(
        f"unsupported calendar {name!r}; supported calendars are TARGET, UK, US, Germany, France, Japan, "
        "WeekendsOnly, and NullCalendar"
    )


def _calendar_name_from_ore_tokens(tokens: tuple[str, ...]) -> str | None:
    """Resolve supported ORE currency calendar aliases from source tokens.

    Currency codes use the aliases registered by ORE's CalendarParser. Direct
    calendar names stay explicit; unresolved names return ``None`` so callers
    cannot silently replace an unknown source token with a guessed calendar.
    """
    currency_aliases = {
        "EUR": "TARGET", "USD": "US", "GBP": "UK", "CHF": "Switzerland",
    }
    names = []
    for token in tokens:
        selected = currency_aliases.get(token.strip().upper())
        if selected is None:
            try:
                _calendar(token)
            except SimulationXmlError:
                return None
            selected = token.strip()
        names.append(selected)
    return ",".join(names) if names else None


def _day_counter(name: str) -> ql.DayCounter:
    key = re.sub(r"[^A-Z0-9]", "", name.upper())
    if key in {"ACTUALACTUAL", "ACTUALACTUALISDA", "AA", "AAISDA", "AASDA"}:
        return ql.ActualActual(ql.ActualActual.ISDA)
    if key in {"ACTUALACTUALISMA", "AAISMA"}:
        return ql.ActualActual(ql.ActualActual.ISMA)
    if key in {"ACTUALACTUALAFB", "AAAFB"}:
        return ql.ActualActual(ql.ActualActual.AFB)
    if key in {"ACTUAL360", "ACT360", "A360"}:
        return ql.Actual360()
    if key in {"ACTUAL365FIXED", "ACTUAL365F", "ACT365", "ACT365F", "A365", "A365F"}:
        return ql.Actual365Fixed()
    if key in {"30360", "30U360", "30360USA"}:
        return ql.Thirty360(ql.Thirty360.USA)
    if key in {"30E360", "30E360EUROPEAN"}:
        return ql.Thirty360(ql.Thirty360.European)
    raise SimulationXmlError(f"unsupported day counter {name!r}")

def _parse_grid_input(node: ET.Element) -> GridInput:
    raw_nodes = _children(node, "Grid")
    if not raw_nodes:
        raise SimulationXmlError("Parameters is missing required Grid")
    pieces: list[str] = []
    for grid_node in raw_nodes:
        pieces.extend(part.strip() for part in (grid_node.text or "").split(",") if part.strip())
    if not pieces:
        raise SimulationXmlError("Parameters/Grid must not be empty")
    source = ",".join(pieces)

    # Native DateGrid treats one or two tokens beginning with an integer as a
    # uniform count/spacing declaration. A count alone means annual spacing.
    if len(pieces) <= 2 and re.fullmatch(r"\d+", pieces[0]):
        count = int(pieces[0])
        if count <= 0:
            raise SimulationXmlError("uniform grid count must be positive")
        spacing = parse_period(pieces[1]) if len(pieces) == 2 else PeriodSpec(1, "Y", "1Y")
        return GridInput(source, "uniform", count=count, spacing=spacing)
    return GridInput(
        source, "explicit",
        periods=tuple(parse_period(piece, allow_zero=True) for piece in pieces),
    )


def _uniform_periods(grid: GridInput) -> tuple[PeriodSpec, ...]:
    assert grid.kind == "uniform" and grid.count is not None and grid.spacing is not None
    spacing = grid.spacing
    if spacing.unit == "D":
        # Native ORE's N,1D form means N working-day steps, not N calendar days.
        return tuple(PeriodSpec(i, "D", f"{i}D") for i in range(1, grid.count + 1))
    return tuple(
        PeriodSpec(spacing.amount * i, spacing.unit, f"{spacing.amount * i}{spacing.unit}")
        for i in range(1, grid.count + 1)
    )


def _adjust_grid_date(asof: date, period: PeriodSpec, calendar: ql.Calendar) -> date:
    anchor = _ql_date(asof)
    if period.unit == "D":
        result = calendar.adjust(anchor + _ql_period(period), ql.Following)
    else:
        result = calendar.advance(anchor, _ql_period(period), ql.Following, False)
    return _py_date(result)


def _working_day_periods(grid: GridInput, asof: date,
                         calendar: ql.Calendar) -> tuple[PeriodSpec, ...]:
    assert grid.kind == "uniform" and grid.count is not None
    result: list[PeriodSpec] = []
    current = _ql_date(asof)
    asof_ql = _ql_date(asof)
    for _ in range(grid.count):
        current = calendar.advance(current, 1, ql.Days, ql.Following, False)
        offset = current - asof_ql
        result.append(PeriodSpec(offset, "D", f"{offset}D"))
    return tuple(result)


def _close_out_grid(future_dates: tuple[date, ...], lag: PeriodSpec,
                    mode: str, calendar: ql.Calendar) -> CloseOutGrid:
    if lag.amount == 0 and lag.unit == "D":
        # ORE's 0D mode pairs each valuation event with the next grid event.
        if len(future_dates) <= 1:
            valuations = future_dates
            close_outs: tuple[date, ...] = ()
            pairs: tuple[tuple[date, date], ...] = ()
        else:
            valuations = future_dates[:-1]
            close_outs = future_dates[1:]
            pairs = tuple(zip(valuations, close_outs))
    else:
        valuations = future_dates
        close_dates: list[date] = []
        for valuation_date in valuations:
            anchor = _ql_date(valuation_date)
            if lag.unit == "D":
                close_date = calendar.adjust(anchor + _ql_period(lag), ql.Following)
            else:
                close_date = calendar.advance(anchor, _ql_period(lag), ql.Following, False)
            close_dates.append(_py_date(close_date))
        close_outs = tuple(close_dates)
        pairs = tuple(zip(valuations, close_outs))
    valuation_set, close_out_set = set(valuations), set(close_outs)
    union = tuple(sorted(valuation_set | close_out_set))
    return CloseOutGrid(
        lag=lag,
        mode=mode,  # type: ignore[arg-type]
        valuation_dates=tuple(valuations),
        close_out_dates=tuple(close_outs),
        dates=union,
        is_valuation_date=tuple(day in valuation_set for day in union),
        is_close_out_date=tuple(day in close_out_set for day in union),
        valuation_to_close_out=pairs,
    )


def _resolve_grid(grid: GridInput, asof: date, calendar_name: str,
                  day_counter: ql.DayCounter, close_out_lag: PeriodSpec | None,
                  mpor_mode: str, *, calendar: ql.Calendar | None = None) -> ResolvedDateGrid:
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise SimulationXmlError("valuation_date must be a datetime.date")
    calendar = calendar if calendar is not None else _calendar(calendar_name)
    if grid.kind == "uniform" and grid.spacing is not None and grid.spacing.unit == "D":
        periods = _working_day_periods(grid, asof, calendar)
    elif grid.kind == "uniform":
        periods = _uniform_periods(grid)
    else:
        periods = grid.periods

    adjusted = tuple(_adjust_grid_date(asof, period, calendar) for period in periods)
    if any(later < earlier for earlier, later in zip(adjusted, adjusted[1:])):
        raise SimulationXmlError("adjusted grid dates must preserve the input tenor order")

    dates: list[date] = [asof]
    mapping: list[int] = []
    for pillar in adjusted:
        if pillar < dates[-1]:
            raise SimulationXmlError("adjusted grid date precedes the valuation date or prior pillar")
        if pillar == dates[-1]:
            mapping.append(len(dates) - 1)
        else:
            dates.append(pillar)
            mapping.append(len(dates) - 1)

    ql_asof = _ql_date(asof)
    times = tuple(
        float(day_counter.yearFraction(ql_asof, _ql_date(day)))
        for day in dates
    )
    if any(not isfinite(value) for value in times):
        raise SimulationXmlError("resolved model times must be finite")
    future_dates = tuple(dates[1:])
    close_grid = (
        _close_out_grid(future_dates, close_out_lag, mpor_mode, calendar)
        if close_out_lag is not None else None
    )
    return ResolvedDateGrid(
        valuation_date=asof,
        calendar_name=calendar_name,
        day_counter_name=day_counter.name(),
        source_periods=periods,
        future_pillars=future_dates,
        dates=tuple(dates),
        model_times=times,
        source_to_grid_indices=tuple(mapping),
        close_out_grid=close_grid,
    )
