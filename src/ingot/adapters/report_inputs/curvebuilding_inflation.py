"""Build source-selected CPI fixing series on an ORE curves-report grid."""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_inflation_curve import (
    calibrate_ore_inflation_curve, resolve_inflation_definition,
)
from ingot.adapters.market_inputs.ore_inflation_market import _typed_curve
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.conventions.inflation import inflation_fixing_scope, inflation_index


def build_inflation_series(
    selected: tuple[tuple[str, str, str], ...], *,
    curve_config: bytes, conventions: bytes, market_data_path: Path,
    fixing_data: bytes, yields: Mapping[str, ql.YieldTermStructure], asof: date,
    grid: tuple[tuple[str, date], ...], provenance: str,
) -> tuple[dict[str, tuple[float, ...]], dict[str, str], tuple[tuple[str, int, float], ...]]:
    """Resolve each configured zero-inflation index's dated CPI fixing levels.

    Native ORE reports ZeroInflationIndex::fixing(date), not curve zero rates.
    Preserve each source-selected nominal dependency and monthly CPI history;
    seasonality and observation-date behavior are those of the same calibrated
    QuantLib index contract used for inflation pricing.
    """
    inflation = tuple(item for item in selected if item[0] == "inflation")
    if not inflation:
        return {}, {}, ()
    config = ET.fromstring(curve_config)
    convention_root = ET.fromstring(conventions)
    history = parse_global_fixings(fixing_data.decode("utf-8"))
    values: dict[str, tuple[float, ...]] = {}
    blockers: dict[str, str] = {}
    residuals: list[tuple[str, int, float]] = []
    for _, name, reference in inflation:
        if reference in values or reference in blockers:
            continue
        try:
            definition = resolve_inflation_definition(config, reference)
            if reference.split("/")[1] != name or definition.findtext("Type") != "ZC":
                raise ValueError("zero-inflation mapping must select a named ZC index")
            nominal_ref = (definition.findtext("NominalTermStructure") or "").strip()
            if nominal_ref not in yields:
                raise ValueError(f"selected inflation nominal dependency {nominal_ref!r} is unavailable")
            nominal = _typed_curve(nominal_ref, yields[nominal_ref], provenance)
            calibration = calibrate_ore_inflation_curve(
                reference=reference, kind="ZC", configuration=config,
                conventions=convention_root, asof=asof, market_file=market_data_path,
                fixings=history, nominal_curves={nominal_ref: nominal},
                provenance=provenance,
            )
            curve = calibration.curve
            with inflation_fixing_scope(curve.asof, curve.index_name, curve.history):
                handle = ql.ZeroInflationTermStructureHandle(curve.to_quantlib())
                index = inflation_index(curve.index_name, handle)
                series = tuple(float(index.fixing(ql.Date.from_date(day))) for _, day in grid)
            if len(series) != len(grid) or any(not isfinite(value) or value <= 0 for value in series):
                raise ValueError("zero-inflation index produced invalid CPI levels")
            values[reference] = series
            residuals.append((reference, len(calibration.quote_residuals),
                              calibration.max_abs_quote_residual))
        except (ValueError, RuntimeError, KeyError, UnicodeDecodeError) as exc:
            blockers[reference] = f"selected inflation curve builder failed: {exc}"
    return values, blockers, tuple(sorted(residuals))
