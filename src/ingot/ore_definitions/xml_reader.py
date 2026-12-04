"""Read ORE Simulation XML into INGOT-owned immutable input definitions."""
from __future__ import annotations

from datetime import date, datetime
from math import isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.ore_definitions.types import (
    CloseOutGrid, CorrelationSpec, CrossAssetModel, ExecutionCapability, GridInput,
    LgmModelSpec, LgmParameterSpec, MarketDefinition, MarketNodeTenors, ModelResolution,
    Parameters, PeriodSpec, ResolvedDateGrid, SimulationXmlDefinitions,
    XmlElementRecord, YieldCurveConfiguration,
)


class SimulationXmlError(ValueError):
    """Malformed, unknown, or unsupported simulation XML input."""


_PERIOD_RE = re.compile(r"\s*(\d+)\s*([DWMY])\s*", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"[A-Z]{3}\Z")
_KNOWN_SEQUENCES = {
    "sobolbrowniangenerator": "SobolBrownianGenerator",
    "sobolbrownianbridge": "SobolBrownianBridge",
    "burley2020sobolbrownianbridge": "Burley2020SobolBrownianBridge",
    "sobol": "Sobol",
    "mersennetwister": "MersenneTwister",
    "mersennetwisterantithetic": "MersenneTwisterAntithetic",
}
_PARAMETER_FIELDS = {
    "Calendar", "DayCounter", "Grid", "Sequence", "Seed", "Samples",
    "Ordering", "DirectionIntegers", "CloseOutLag", "MporMode",
    "TimeStepsPerYear", "Discretization",
}
_MODEL_FIELDS = {
    "Discretization", "SalvagingAlgorithm", "IntegrationPolicy",
    "PiecewiseIntegration", "DomesticCcy", "Currencies", "Equities",
    "InflationIndices", "CreditNames", "Commodities", "BootstrapTolerance",
    "Measure", "InterestRateModels", "ForeignExchangeModels", "EquityModels",
    "InflationIndexModels", "CreditModels", "CommodityModels",
    "CreditStates", "InstantaneousCorrelations",
}
_MARKET_FIELDS = {
    "BaseCurrency", "Currencies", "BenchmarkCurves", "YieldCurves", "Indices",
    "SwapIndices", "FxRates", "SwaptionVolatilities", "YieldVolatilities",
    "Correlations", "CapFloorVolatilities", "YYCapFloorVolatilities",
    "CPICapFloorVolatilities", "DefaultCurves", "Equities", "CDSVolatilities",
    "FxVolatilities", "EquityVolatilities", "ZeroInflationIndexCurves",
    "YYInflationIndexCurves", "AggregationScenarioDataIndices",
    "AggregationScenarioDataCurrencies", "Securities", "CPRs",
    "BaseCorrelations", "Commodities", "CommodityVolatilities", "CreditStates",
    "AggregationScenarioDataCreditStates", "AggregationScenarioDataSurvivalWeights",
    "CurveAlgebra",
}
_VOLATILITY_SECTIONS = {
    "SwaptionVolatilities", "YieldVolatilities", "CapFloorVolatilities",
    "YYCapFloorVolatilities", "CPICapFloorVolatilities", "CDSVolatilities",
    "FxVolatilities", "EquityVolatilities", "CommodityVolatilities",
}


def parse_period(value: str, *, allow_zero: bool = False) -> PeriodSpec:
    match = _PERIOD_RE.fullmatch(value)
    if not match:
        raise SimulationXmlError(
            f"invalid period {value!r}; expected an integer followed by D, W, M, or Y"
        )
    amount = int(match.group(1))
    if amount == 0 and not allow_zero:
        raise SimulationXmlError(f"period {value!r} must be positive")
    return PeriodSpec(amount, match.group(2).upper(), value.strip().upper())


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


def _children(node: ET.Element, name: str | None = None) -> list[ET.Element]:
    children = list(node)
    return children if name is None else [child for child in children if child.tag == name]


def _one(node: ET.Element, name: str, *, required: bool = False) -> ET.Element | None:
    found = _children(node, name)
    if len(found) > 1:
        raise SimulationXmlError(f"{node.tag} contains duplicate {name} elements")
    if required and not found:
        raise SimulationXmlError(f"{node.tag} is missing required {name}")
    return found[0] if found else None


def _text(node: ET.Element, name: str, *, required: bool = False,
          default: str | None = None) -> str | None:
    child = _one(node, name, required=required)
    if child is None:
        return default
    value = (child.text or "").strip()
    if required and not value:
        raise SimulationXmlError(f"{node.tag}/{name} must not be empty")
    return value


def _check_children(node: ET.Element, allowed: set[str], *,
                    repeatable: frozenset[str] = frozenset()) -> None:
    seen: set[str] = set()
    for child in _children(node):
        if child.tag not in allowed:
            raise SimulationXmlError(f"unknown {node.tag} field {child.tag!r}")
        if child.tag in seen and child.tag not in repeatable:
            raise SimulationXmlError(f"{node.tag} contains duplicate {child.tag} elements")
        seen.add(child.tag)


def _check_attributes(node: ET.Element, allowed: set[str]) -> None:
    unknown = set(node.attrib) - allowed
    if unknown:
        raise SimulationXmlError(
            f"unknown {node.tag} attribute(s): {', '.join(sorted(unknown))}"
        )


def _parse_list_text(node: ET.Element, name: str, *, required: bool = False) -> tuple[str, ...]:
    values: list[str] = []
    for child in _children(node, name):
        values.extend(item.strip() for item in (child.text or "").split(",") if item.strip())
    if required and not values:
        raise SimulationXmlError(f"{node.tag}/{name} must contain at least one value")
    return tuple(values)


def _parse_float_list(node: ET.Element, name: str, *, required: bool = False) -> tuple[float, ...]:
    raw = _parse_list_text(node, name, required=required)
    try:
        values = tuple(float(value) for value in raw)
    except ValueError as exc:
        raise SimulationXmlError(f"{node.tag}/{name} must contain numeric values") from exc
    if any(not isfinite(value) for value in values):
        raise SimulationXmlError(f"{node.tag}/{name} values must be finite")
    return values


def _parse_bool(value: str, label: str) -> bool:
    key = value.strip().casefold()
    if key in {"true", "1", "yes"}:
        return True
    if key in {"false", "0", "no"}:
        return False
    raise SimulationXmlError(f"{label} must be true or false, got {value!r}")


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
                  mpor_mode: str) -> ResolvedDateGrid:
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise SimulationXmlError("valuation_date must be a datetime.date")
    calendar = _calendar(calendar_name)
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


def _parse_discretization(value: str | None) -> str:
    if value is None:
        return "Exact"
    key = value.strip().casefold()
    if key == "exact":
        return "Exact"
    if key == "euler":
        return "Euler"
    raise SimulationXmlError(f"unknown Discretization {value!r}")


def _parse_parameters(node: ET.Element, valuation_date: date | None) -> Parameters:
    _check_children(node, _PARAMETER_FIELDS, repeatable=frozenset({"Grid"}))
    calendar_name = _text(node, "Calendar", required=True)
    _calendar(calendar_name)
    raw_day_counter = _text(node, "DayCounter")
    day_counter = _day_counter(raw_day_counter or "Actual/Actual (ISDA)")
    grid = _parse_grid_input(node)

    sequence_raw = _text(node, "Sequence", required=True)
    try:
        sequence = _KNOWN_SEQUENCES[sequence_raw.casefold()]
    except KeyError as exc:
        raise SimulationXmlError(f"unsupported sequence {sequence_raw!r}") from exc
    try:
        seed = int(_text(node, "Seed", required=True))
        samples = int(_text(node, "Samples", required=True))
    except (TypeError, ValueError) as exc:
        raise SimulationXmlError("Seed and Samples must be integers") from exc
    if seed < 0:
        raise SimulationXmlError("Seed must be non-negative")
    if samples <= 0:
        raise SimulationXmlError("Samples must be positive")

    raw_disc = _text(node, "Discretization")
    discretization = _parse_discretization(raw_disc) if raw_disc else None
    raw_lag = _text(node, "CloseOutLag")
    close_out_lag = parse_period(raw_lag, allow_zero=True) if raw_lag else None
    mpor_mode = _text(node, "MporMode") or "ActualDate"
    if mpor_mode not in {"ActualDate", "StickyDate"}:
        raise SimulationXmlError(f"unknown MporMode {mpor_mode!r}")
    raw_steps = _text(node, "TimeStepsPerYear")
    try:
        steps = int(raw_steps) if raw_steps is not None else None
    except ValueError as exc:
        raise SimulationXmlError("TimeStepsPerYear must be an integer") from exc
    if steps is not None and steps < 0:
        raise SimulationXmlError("TimeStepsPerYear must be non-negative")

    date_grid = None
    if valuation_date is not None:
        date_grid = _resolve_grid(
            grid, valuation_date, calendar_name, day_counter,
            close_out_lag, mpor_mode,
        )
    return Parameters(
        calendar=calendar_name,
        day_counter=day_counter.name(),
        grid=grid,
        date_grid=date_grid,
        sequence=sequence,
        seed=seed,
        samples=samples,
        discretization=discretization,
        close_out_lag=close_out_lag,
        mpor_mode=mpor_mode,  # type: ignore[arg-type]
        time_steps_per_year=steps,
        ordering=_text(node, "Ordering") or "Steps",
        direction_integers=_text(node, "DirectionIntegers") or "JoeKuoD7",
    )


def _parse_parameter_spec(node: ET.Element, *, calibration_type: str,
                          kind: str) -> LgmParameterSpec:
    if kind == "volatility":
        allowed = {"Calibrate", "VolatilityType", "ParamType", "TimeGrid", "InitialValue"}
        type_field = "VolatilityType"
    else:
        allowed = {"Calibrate", "ReversionType", "ParamType", "TimeGrid", "InitialValue"}
        type_field = "ReversionType"
    _check_children(node, allowed, repeatable=frozenset({"TimeGrid", "InitialValue"}))
    calibrate = _parse_bool(
        _text(node, "Calibrate", required=True), f"{node.tag}/Calibrate",
    )
    model_type = _text(node, type_field, required=True)
    if model_type.casefold() not in {"hagan", "hullwhite"}:
        raise SimulationXmlError(f"unsupported {node.tag}/{type_field} {model_type!r}")
    raw_parameter_type = _text(node, "ParamType", required=True)
    if raw_parameter_type.casefold() not in {"constant", "piecewise"}:
        raise SimulationXmlError(f"unsupported {node.tag}/ParamType {raw_parameter_type!r}")
    parameter_type = "Constant" if raw_parameter_type.casefold() == "constant" else "Piecewise"
    times = _parse_float_list(node, "TimeGrid")
    values = _parse_float_list(node, "InitialValue", required=True)
    if any(time <= 0 for time in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise SimulationXmlError(f"{node.tag}/TimeGrid must be strictly increasing and positive")
    if kind == "volatility" and any(value < 0 for value in values):
        raise SimulationXmlError("LGM volatility InitialValue entries must be non-negative")
    if parameter_type == "Constant" and (times or len(values) != 1):
        raise SimulationXmlError(f"constant {node.tag} needs one value and no time grid")
    bootstrap_start = calibrate and calibration_type.casefold() == "bootstrap"
    if parameter_type == "Piecewise" and not bootstrap_start and len(values) != len(times) + 1:
        raise SimulationXmlError(
            f"piecewise {node.tag} needs one more InitialValue than TimeGrid entries"
        )
    values_role = "calibration_starting_values" if calibrate else "fixed"
    return LgmParameterSpec(parameter_type, times, values, calibrate, values_role)


def _currency(value: str, label: str) -> str:
    result = value.strip().upper()
    if not _CURRENCY_RE.fullmatch(result):
        raise SimulationXmlError(f"{label} must be a three-letter currency code, got {value!r}")
    return result


def _parse_lgm(node: ET.Element) -> LgmModelSpec:
    allowed = {
        "Qualifier", "Currency", "CalibrationType", "Volatility", "Reversion",
        "ParameterTransformation", "FloatSpreadMapping", "OptionExpiries",
        "OptionTerms", "OptionStrikes",
    }
    _check_children(node, allowed)
    _check_attributes(node, {"qualifier", "currency"})
    qualifier_node = _one(node, "Qualifier")
    currency_node = _one(node, "Currency")
    if qualifier_node is not None and currency_node is not None:
        raise SimulationXmlError("LGM cannot contain both Qualifier and Currency")
    qualifier_attr = node.attrib.get("qualifier") or node.attrib.get("currency")
    qualifier_child = (
        qualifier_node.text if qualifier_node is not None else
        currency_node.text if currency_node is not None else None
    )
    if qualifier_attr and qualifier_child and qualifier_attr.strip() != qualifier_child.strip():
        raise SimulationXmlError("LGM currency qualifier attribute conflicts with its child")
    qualifier = (qualifier_attr or qualifier_child or "default").strip()
    if qualifier.casefold() != "default":
        qualifier = _currency(qualifier, "LGM Qualifier")

    calibration_type = _text(node, "CalibrationType", required=True)
    normalized = calibration_type.casefold()
    calibration_types = {
        "bootstrap": "Bootstrap",
        "bestfit": "BestFit",
        "firstbestfitthenbootstrap": "FirstBestFitThenBootstrap",
        "statisticalwithriskneutralvolatility": "StatisticalWithRiskNeutralVolatility",
        "none": "None",
    }
    try:
        calibration_type = calibration_types[normalized]
    except KeyError as exc:
        raise SimulationXmlError(f"unknown LGM CalibrationType {calibration_type!r}") from exc

    vol_node = _one(node, "Volatility", required=True)
    rev_node = _one(node, "Reversion", required=True)
    volatility = _parse_parameter_spec(
        vol_node, calibration_type=calibration_type, kind="volatility",
    )
    reversion = _parse_parameter_spec(
        rev_node, calibration_type=calibration_type, kind="reversion",
    )
    vol_type = _text(vol_node, "VolatilityType", required=True)
    rev_type = _text(rev_node, "ReversionType", required=True)

    transform = _one(node, "ParameterTransformation")
    if transform is not None:
        _check_children(transform, {"ShiftHorizon", "Scaling"})
        shift_raw = _text(transform, "ShiftHorizon", required=True)
        scale_raw = _text(transform, "Scaling", required=True)
        try:
            shift_horizon, scaling = float(shift_raw), float(scale_raw)
        except (TypeError, ValueError) as exc:
            raise SimulationXmlError("LGM ShiftHorizon and Scaling must be numeric") from exc
    else:
        shift_horizon, scaling = 0.0, 1.0
    if not isfinite(shift_horizon) or shift_horizon < 0:
        raise SimulationXmlError("LGM ShiftHorizon must be finite and non-negative")
    if not isfinite(scaling) or scaling <= 0:
        raise SimulationXmlError("LGM Scaling must be finite and positive")
    spread_mapping = _text(node, "FloatSpreadMapping") or "proRata"
    if spread_mapping.casefold() not in {"nextcoupon", "prorata", "simple"}:
        raise SimulationXmlError(f"unknown LGM FloatSpreadMapping {spread_mapping!r}")
    return LgmModelSpec(
        qualifier=qualifier,
        calibration_type=calibration_type,
        volatility_type=vol_type,
        reversion_type=rev_type,
        volatility=volatility,
        reversion=reversion,
        shift_horizon=shift_horizon,
        scaling=scaling,
        float_spread_mapping=spread_mapping,
        calibration_expiries=_parse_list_text(node, "OptionExpiries"),
        calibration_terms=_parse_list_text(node, "OptionTerms"),
        calibration_strikes=_parse_list_text(node, "OptionStrikes"),
    )


def _parse_factor(value: str, label: str) -> str:
    result = value.strip()
    if ":" not in result:
        raise SimulationXmlError(f"{label} must use TYPE:NAME form")
    factor_type, name = result.split(":", 1)
    if factor_type.upper() not in {"IR", "FX", "EQ", "INF", "CR", "COM"} or not name.strip():
        raise SimulationXmlError(f"unknown correlation factor {value!r}")
    return f"{factor_type.upper()}:{name.strip().upper()}"


def _parse_correlations(node: ET.Element | None) -> tuple[CorrelationSpec, ...]:
    if node is None:
        return ()
    _check_children(node, {"Correlation"}, repeatable=frozenset({"Correlation"}))
    result: list[CorrelationSpec] = []
    seen: set[tuple[tuple[str, int | None], tuple[str, int | None]]] = set()
    for item in _children(node, "Correlation"):
        _check_attributes(item, {"factor1", "factor2", "index1", "index2"})
        factor1 = _parse_factor(item.attrib.get("factor1", ""), "Correlation/@factor1")
        factor2 = _parse_factor(item.attrib.get("factor2", ""), "Correlation/@factor2")
        try:
            index1 = int(item.attrib["index1"]) if "index1" in item.attrib else None
            index2 = int(item.attrib["index2"]) if "index2" in item.attrib else None
            value = float((item.text or "").strip())
        except ValueError as exc:
            raise SimulationXmlError("correlation indices and value must be numeric") from exc
        if (index1 is not None and index1 < 0) or (index2 is not None and index2 < 0):
            raise SimulationXmlError("correlation factor indices must be non-negative")
        if not isfinite(value) or value < -1.0 or value > 1.0:
            raise SimulationXmlError("correlation value must be finite and between -1 and 1")
        key = tuple(sorted(((factor1, index1), (factor2, index2))))
        if key[0] == key[1]:
            raise SimulationXmlError("a factor cannot be correlated with itself")
        if key in seen:
            raise SimulationXmlError("duplicate instantaneous correlation pair")
        seen.add(key)
        result.append(CorrelationSpec(factor1, factor2, value, index1, index2))
    return tuple(result)


def _parse_cross_asset_model(node: ET.Element, legacy_discretization: str | None,
                             warnings: list[str]) -> CrossAssetModel:
    _check_children(node, _MODEL_FIELDS)
    domestic = _currency(_text(node, "DomesticCcy", required=True), "DomesticCcy")
    currencies_node = _one(node, "Currencies", required=True)
    _check_children(currencies_node, {"Currency"}, repeatable=frozenset({"Currency"}))
    currencies = tuple(
        _currency((item.text or "").strip(), "CrossAssetModel/Currencies/Currency")
        for item in _children(currencies_node, "Currency")
    )
    if not currencies or len(set(currencies)) != len(currencies):
        raise SimulationXmlError("CrossAssetModel/Currencies must be non-empty and unique")
    if domestic not in currencies:
        raise SimulationXmlError("DomesticCcy must appear in CrossAssetModel/Currencies")

    tolerance_raw = _text(node, "BootstrapTolerance", required=True)
    try:
        tolerance = float(tolerance_raw)
    except (TypeError, ValueError) as exc:
        raise SimulationXmlError("BootstrapTolerance must be numeric") from exc
    if not isfinite(tolerance) or tolerance <= 0:
        raise SimulationXmlError("BootstrapTolerance must be finite and positive")

    raw_measure = _text(node, "Measure") or ""
    if raw_measure and raw_measure.casefold() not in {"lgm", "ba"}:
        raise SimulationXmlError(f"unknown CrossAssetModel Measure {raw_measure!r}")
    measure = (
        "LGM" if raw_measure.casefold() == "lgm" else
        "BA" if raw_measure.casefold() == "ba" else ""
    )
    raw_discretization = _text(node, "Discretization")
    if raw_discretization is not None:
        discretization = _parse_discretization(raw_discretization)
        if legacy_discretization is not None:
            warnings.append(
                "Parameters/Discretization is deprecated when CrossAssetModel/Discretization is present; "
                "the CrossAssetModel value is effective."
            )
    elif legacy_discretization is not None:
        discretization = legacy_discretization
        warnings.append("Parameters/Discretization is deprecated; use CrossAssetModel/Discretization.")
    else:
        discretization = "Exact"

    lgm_models: list[LgmModelSpec] = []
    unsupported: list[str] = []
    unsupported_data: list[XmlElementRecord] = []
    ir_node = _one(node, "InterestRateModels")
    if ir_node is not None:
        _check_children(ir_node, {"LGM", "HWModel"}, repeatable=frozenset({"LGM", "HWModel"}))
        if _children(ir_node, "LGM") and _children(ir_node, "HWModel"):
            raise SimulationXmlError("InterestRateModels cannot mix LGM and HWModel definitions")
        lgm_models.extend(_parse_lgm(child) for child in _children(ir_node, "LGM"))
        if _children(ir_node, "HWModel"):
            unsupported.append("InterestRateModels/HWModel")
            unsupported_data.extend(_record_element(child) for child in _children(ir_node, "HWModel"))

    # These are valid ORE model sections, but this reader only types IR LGM.
    for section in (
        "ForeignExchangeModels", "EquityModels", "InflationIndexModels",
        "CreditModels", "CommodityModels", "CreditStates",
    ):
        if _one(node, section) is not None:
            unsupported.append(section)
            unsupported_data.append(_record_element(_one(node, section)))

    # Retain non-IR asset coordinates and mark them as unsupported by this
    # LGM-focused reader even when their matching model section is absent.
    for section in ("Equities", "InflationIndices", "CreditNames", "Commodities"):
        coordinate_node = _one(node, section)
        if coordinate_node is not None and _children(coordinate_node):
            unsupported.append(section)
            unsupported_data.append(_record_element(coordinate_node))

    by_qualifier: dict[str, LgmModelSpec] = {}
    for model_spec in lgm_models:
        key = "default" if model_spec.qualifier.casefold() == "default" else model_spec.qualifier
        if key in by_qualifier:
            raise SimulationXmlError(f"duplicate LGM model qualifier {key!r}")
        by_qualifier[key] = model_spec
    resolutions: dict[str, ModelResolution] = {}
    if lgm_models:
        for currency in currencies:
            model_spec = by_qualifier.get(currency)
            source_qualifier = currency
            if model_spec is None:
                model_spec = by_qualifier.get("default")
                source_qualifier = "default"
            if model_spec is None:
                raise SimulationXmlError(
                    f"no currency-specific or default LGM model is configured for {currency}"
                )
            resolutions[currency] = ModelResolution(
                currency, model_spec, source_qualifier,
            )

    correlations = _parse_correlations(_one(node, "InstantaneousCorrelations"))
    piecewise_raw = _text(node, "PiecewiseIntegration")
    piecewise = (
        _parse_bool(piecewise_raw, "CrossAssetModel/PiecewiseIntegration")
        if piecewise_raw else True
    )
    return CrossAssetModel(
        domestic_currency=domestic,
        currencies=currencies,
        measure=measure,
        discretization=discretization,
        bootstrap_tolerance=tolerance,
        interest_rate_models=tuple(lgm_models),
        resolved_interest_rate_models=resolutions,
        correlations=correlations,
        unsupported_model_sections=tuple(unsupported),
        unsupported_model_data=tuple(unsupported_data),
        salvaging_algorithm=_text(node, "SalvagingAlgorithm") or "None",
        integration_policy=_text(node, "IntegrationPolicy") or "",
        piecewise_integration=piecewise,
    )


def _record_element(node: ET.Element) -> XmlElementRecord:
    return XmlElementRecord(
        name=node.tag,
        text=(node.text or "").strip(),
        attributes=tuple(sorted((str(key), str(value)) for key, value in node.attrib.items())),
        children=tuple(_record_element(child) for child in _children(node)),
    )


def _periods_from_text(text: str, label: str) -> tuple[PeriodSpec, ...]:
    periods: list[PeriodSpec] = []
    for raw in text.split(","):
        value = raw.strip()
        if value:
            try:
                periods.append(parse_period(value))
            except SimulationXmlError as exc:
                raise SimulationXmlError(f"{label}: {exc}") from exc
    return tuple(periods)


def _market_vol_tenors(node: ET.Element, section: str) -> tuple[MarketNodeTenors, ...]:
    found: list[MarketNodeTenors] = []
    period_fields = {"Tenors", "Expiries", "Terms"}

    def visit(parent: ET.Element) -> None:
        for child in _children(parent):
            if child.tag in period_fields:
                coordinate = (
                    child.attrib.get("key") or child.attrib.get("ccy")
                    or child.attrib.get("currency") or ""
                )
                periods = _periods_from_text(
                    child.text or "", f"Market/{section}/{child.tag}",
                )
                if periods:
                    found.append(MarketNodeTenors(section, coordinate, child.tag, periods))
            visit(child)

    visit(node)
    return tuple(found)


def _parse_market(node: ET.Element) -> MarketDefinition:
    _check_children(node, _MARKET_FIELDS)
    base_currency_text = _text(node, "BaseCurrency")
    base_currency = (
        _currency(base_currency_text, "Market/BaseCurrency")
        if base_currency_text else None
    )

    currencies_node = _one(node, "Currencies")
    currencies: tuple[str, ...] = ()
    if currencies_node is not None:
        _check_children(currencies_node, {"Currency"}, repeatable=frozenset({"Currency"}))
        currencies = tuple(
            _currency((item.text or "").strip(), "Market/Currencies/Currency")
            for item in _children(currencies_node, "Currency")
        )
        if len(set(currencies)) != len(currencies):
            raise SimulationXmlError("Market/Currencies entries must be unique")

    curve_configurations: list[YieldCurveConfiguration] = []
    default_interpolation = None
    default_extrapolation = None
    yield_curves = _one(node, "YieldCurves")
    if yield_curves is not None:
        _check_children(yield_curves, {"Configuration"}, repeatable=frozenset({"Configuration"}))
        labels: set[str] = set()
        for config in _children(yield_curves, "Configuration"):
            _check_attributes(config, {"curve"})
            _check_children(
                config, {"Tenors", "Interpolation", "Extrapolation"},
                repeatable=frozenset({"Tenors"}),
            )
            label = (config.attrib.get("curve") or "").strip() or "default"
            if label in labels:
                raise SimulationXmlError(f"duplicate YieldCurves configuration for {label!r}")
            labels.add(label)
            tenors = tuple(
                parse_period(value) for value in _parse_list_text(config, "Tenors")
            )
            interpolation = _text(config, "Interpolation")
            extrapolation = _text(config, "Extrapolation")
            if label == "default":
                default_interpolation = interpolation
                default_extrapolation = extrapolation
            curve_configurations.append(YieldCurveConfiguration(
                label, tenors, interpolation, extrapolation,
            ))

    indices: tuple[str, ...] = ()
    indices_node = _one(node, "Indices")
    if indices_node is not None:
        _check_children(indices_node, {"Index"}, repeatable=frozenset({"Index"}))
        indices = tuple((item.text or "").strip() for item in _children(indices_node, "Index"))
        if any(not index for index in indices) or len(set(indices)) != len(indices):
            raise SimulationXmlError("Market/Indices must contain unique, non-empty names")

    swap_indices: dict[str, str] = {}
    swap_indices_node = _one(node, "SwapIndices")
    if swap_indices_node is not None:
        _check_children(
            swap_indices_node, {"SwapIndex"}, repeatable=frozenset({"SwapIndex"}),
        )
        for item in _children(swap_indices_node, "SwapIndex"):
            _check_children(item, {"Name", "DiscountingIndex"})
            name = _text(item, "Name", required=True)
            discounting = _text(item, "DiscountingIndex", required=True)
            if name in swap_indices:
                raise SimulationXmlError(f"duplicate SwapIndex {name!r}")
            swap_indices[name] = discounting

    volatility_tenors: list[MarketNodeTenors] = []
    for section in sorted(_VOLATILITY_SECTIONS):
        section_node = _one(node, section)
        if section_node is not None:
            volatility_tenors.extend(_market_vol_tenors(section_node, section))

    return MarketDefinition(
        base_currency=base_currency,
        currencies=currencies,
        yield_curve_configurations=tuple(curve_configurations),
        default_interpolation=default_interpolation,
        default_extrapolation=default_extrapolation,
        indices=indices,
        swap_indices=swap_indices,
        volatility_node_tenors=tuple(volatility_tenors),
        recorded_data=tuple(_record_element(child) for child in _children(node)),
    )


def _execution_capability(parameters: Parameters | None,
                          model: CrossAssetModel | None,
                          market: MarketDefinition | None) -> ExecutionCapability:
    reasons: list[str] = [
        "simulation.xml definitions are not connected to an end-to-end scenario execution adapter"
    ]
    if parameters is None:
        reasons.append(
            "Simulation/Parameters is absent; the XML has no scenario date grid or process settings"
        )
    else:
        if parameters.date_grid is None:
            reasons.append("a valuation date is required before the Parameters grid can be resolved")
        if parameters.sequence in {"MersenneTwister", "MersenneTwisterAntithetic"}:
            reasons.append(
                f"ORE {parameters.sequence} has no verified parity mapping to NumPy MT19937 "
                "and is not mapped"
            )
        elif parameters.sequence in {
            "Sobol", "SobolBrownianBridge", "SobolBrownianGenerator",
            "Burley2020SobolBrownianBridge",
        }:
            reasons.append(
                f"ORE {parameters.sequence} has no verified NumPy parity mapping and is not mapped"
            )
        if parameters.discretization == "Euler":
            reasons.append(
                "Euler discretization is parsed but not implemented by the current LGM transition kernel"
            )
        if parameters.time_steps_per_year:
            reasons.append("TimeStepsPerYear is parsed but is not wired into XML scenario execution")
        if parameters.close_out_lag is not None:
            reasons.append(
                "CloseOutLag is parsed as a separate calendar schedule; MPOR execution is not implemented"
            )
        if parameters.mpor_mode == "StickyDate":
            reasons.append(
                "MporMode StickyDate is preserved but sticky-date MPOR execution is not implemented"
            )

    if model is None:
        reasons.append("Simulation/CrossAssetModel is absent; no model specification is available")
    else:
        if not model.interest_rate_models and not model.unsupported_model_sections:
            reasons.append("CrossAssetModel has no supported interest-rate model definitions")
        reasons.extend(
            f"model section {section} is parsed as present but is not supported by the current scenario kernel"
            for section in model.unsupported_model_sections
        )
        for resolution in model.resolved_interest_rate_models.values():
            spec = resolution.model
            if spec.volatility.calibrate or spec.reversion.calibrate:
                reasons.append(
                    f"LGM calibration is requested for {resolution.currency}; the starting values are parsed, "
                    "but calibration is not validated or performed"
                )
            if spec.shift_horizon != 0.0:
                reasons.append(
                    f"LGM ShiftHorizon={spec.shift_horizon:g} for {resolution.currency} "
                    "is parsed but not implemented"
                )
        if model.measure not in {"", "LGM"}:
            reasons.append(
                f"CrossAssetModel Measure {model.measure!r} is not supported by the current scenario kernel"
            )
        if model.discretization == "Euler":
            reasons.append(
                "Euler discretization is parsed but not implemented by the current LGM transition kernel"
            )
    if market is None:
        reasons.append("Simulation/Market is absent; scenario market coordinates are unavailable")
    # Stable order and no duplicate blockers (e.g. Euler in both sections).
    return ExecutionCapability(
        can_execute_simulation_xml=False,
        reasons=tuple(dict.fromkeys(reasons)),
    )


def _root_simulation(source: str | Path | ET.Element) -> ET.Element:
    try:
        if isinstance(source, ET.Element):
            root = source
        elif isinstance(source, Path):
            root = ET.parse(source).getroot()
        elif source.lstrip().startswith("<"):
            root = ET.fromstring(source)
        else:
            root = ET.parse(Path(source)).getroot()
    except (ET.ParseError, OSError, ValueError) as exc:
        raise SimulationXmlError(f"could not read simulation XML: {exc}") from exc
    if root.tag == "Simulation":
        return root
    candidates = _children(root, "Simulation")
    if len(candidates) != 1:
        raise SimulationXmlError("XML must contain exactly one Simulation root or child")
    return candidates[0]


def parse_simulation_xml(source: str | Path | ET.Element, *,
                         valuation_date: date | None = None) -> SimulationXmlDefinitions:
    """Parse simulation.xml without calibrating a model or starting a scenario engine.

    valuation_date is the explicit clock reference used to resolve grid
    tenors into dates and model times. Market-only files parse without one and
    remain available to deterministic-risk callers.
    """
    simulation = _root_simulation(source)
    _check_children(simulation, {"Parameters", "CrossAssetModel", "Market"})
    parameters_node = _one(simulation, "Parameters")
    model_node = _one(simulation, "CrossAssetModel")
    market_node = _one(simulation, "Market")
    warnings: list[str] = []

    parameters = (
        _parse_parameters(parameters_node, valuation_date)
        if parameters_node is not None else None
    )
    model = (
        _parse_cross_asset_model(
            model_node,
            parameters.discretization if parameters is not None else None,
            warnings,
        )
        if model_node is not None else None
    )
    market = _parse_market(market_node) if market_node is not None else None
    return SimulationXmlDefinitions(
        parameters=parameters,
        cross_asset_model=model,
        market=market,
        execution_capability=_execution_capability(parameters, model, market),
        warnings=tuple(warnings),
    )
