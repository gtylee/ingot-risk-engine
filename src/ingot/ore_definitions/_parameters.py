"""Internal simulation XML reader helpers."""
from __future__ import annotations

from datetime import date
import xml.etree.ElementTree as ET
from ingot.ore_definitions.types import Parameters, PeriodSpec
from ingot.ore_definitions._xml_common import SimulationXmlError, _children, _one, _text, _check_children, _parse_bool, parse_period
from ingot.ore_definitions._sobol_options import sobol_options
from ingot.ore_definitions._grid import _calendar, _day_counter, _parse_grid_input, _resolve_grid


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
    "Scenario", "Ordering", "DirectionIntegers", "CloseOutLag", "MporMode",
    "TimeStepsPerYear", "Discretization",
}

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
    ordering, directions = sobol_options(node)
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
        ordering=ordering,
        direction_integers=directions,
    )
