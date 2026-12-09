"""Shared native signed marks, legal netting and static-credit integration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Mapping

import numpy as np

from ingot.domain.native_analytics import (
    NativeCreditConfiguration, NativeExposureResult, NativeXvaResult,
)
from ingot.domain.validation import _text
from ingot.exposure.kernels import (
    CreditInputs, NettingAssignments, TradeMarkCube, deflate_marks,
    numeraire_paths_from_scenario, aggregate_exposures, aggregate_raw_exposures,
    compute_cva_dva,
)
from ingot.simulation.paths import ScenarioPaths


@dataclass(frozen=True, slots=True, kw_only=True)
class CounterpartyMarkAssignment:
    """Explicit assignment of one signed mark to its legal netting owner."""

    trade_id: str
    netting_set: str
    counterparty: str

    def __post_init__(self):
        for name in ("trade_id", "netting_set", "counterparty"):
            object.__setattr__(self, name, _text(getattr(self, name), name))


def counterparties_by_netting(
    assignments: Iterable[CounterpartyMarkAssignment],
) -> dict[str, str]:
    counterparties = {}
    trades = set()
    for row in assignments:
        if not isinstance(row, CounterpartyMarkAssignment):
            raise TypeError("typed counterparty mark assignments required")
        if row.trade_id in trades:
            raise ValueError("duplicate mark assignment trade ID")
        trades.add(row.trade_id)
        previous = counterparties.setdefault(row.netting_set, row.counterparty)
        if previous != row.counterparty:
            raise ValueError("a netting set cannot mix counterparties")
    return counterparties


def netting_assignments(rows: tuple[CounterpartyMarkAssignment, ...]) -> NettingAssignments:
    counterparties_by_netting(rows)
    return NettingAssignments(tuple(row.trade_id for row in rows),
                              tuple(row.netting_set for row in rows))


def validate_credit_coverage(
    *, credit: NativeCreditConfiguration | None,
    assignments: tuple[CounterpartyMarkAssignment, ...],
    asof: date,
) -> dict[str, object]:
    counterparties = counterparties_by_netting(assignments)
    if credit is None:
        if counterparties:
            raise ValueError("XVA requires explicit static netting-set credit configuration")
        return {}
    if not isinstance(credit, NativeCreditConfiguration):
        raise TypeError("typed static netting-set credit configuration required")
    configured = {row.netting_set: row for row in credit.netting_sets}
    if set(configured) != set(counterparties):
        raise ValueError("credit inputs must cover each portfolio netting set exactly")
    for netting, config in configured.items():
        if (counterparties[netting] != config.counterparty
                or config.counterparty_curve.reference_date != asof):
            raise ValueError("credit counterparty/reference date differs from netting set")
    return configured


def credit_inputs_for_assignments(
    *, credit: NativeCreditConfiguration, assignments: tuple[CounterpartyMarkAssignment, ...],
    dates: tuple[date, ...], clock_id: str,
) -> dict[str, CreditInputs]:
    """Sample supplied survival curves on the exact scenario date axis."""
    configured = validate_credit_coverage(credit=credit, assignments=assignments, asof=dates[0])
    result = {}
    for netting, config in configured.items():
        cp, own = config.counterparty_curve, config.own_curve
        result[netting] = CreditInputs(
            dates, tuple(cp.survival(d) for d in dates), tuple(own.survival(d) for d in dates),
            config.counterparty_recovery, config.own_recovery, clock_id,
            f"native:{netting};{cp.provenance};{own.provenance}")
    return result


def raw_mark_cube(
    *, paths: ScenarioPaths, marks: Mapping[str, np.ndarray], trade_ids: tuple[str, ...],
) -> TradeMarkCube:
    """Once-converted reporting-currency marks, from [date,path] to [trade,path,date]."""
    if set(marks) != set(trade_ids):
        raise ValueError("native marks must exactly cover portfolio trade IDs")
    shape = (len(paths.grid.calendar_dates), len(paths.path_ids))
    if any(np.asarray(marks[key]).shape != shape for key in trade_ids):
        raise ValueError("native marks must match the shared [date,path] axis")
    return TradeMarkCube(trade_ids, paths.grid.calendar_dates,
                        np.stack([np.asarray(marks[key]).T for key in trade_ids]),
                        paths.base_currency, paths.grid.model_clock, paths.path_ids, paths.identity)


def exposure_from_mark_assignments(
    *, paths: ScenarioPaths, marks: Mapping[str, np.ndarray],
    assignments: tuple[CounterpartyMarkAssignment, ...],
    quantile: float, observations: tuple[date, ...],
) -> NativeExposureResult:
    """Net signed marks before positive parts; divide by domestic numeraire once."""
    netting = netting_assignments(assignments)
    raw = raw_mark_cube(paths=paths, marks=marks, trade_ids=netting.trade_ids)
    deflated = deflate_marks(raw, numeraire_paths_from_scenario(paths, paths.measure_currency))
    return NativeExposureResult(
        raw, deflated, netting, aggregate_raw_exposures(raw, netting, quantile=quantile),
        aggregate_exposures(deflated, netting, quantile=quantile), observations)


def xva_for_assignments(
    *, credit: NativeCreditConfiguration, exposure: NativeExposureResult,
    assignments: tuple[CounterpartyMarkAssignment, ...],
) -> NativeXvaResult:
    if netting_assignments(assignments) != exposure.assignments:
        raise ValueError("credit assignment axes differ from exposure result")
    credits = credit_inputs_for_assignments(credit=credit, assignments=assignments,
        dates=exposure.raw_cube.dates, clock_id=exposure.raw_cube.clock_id)
    return NativeXvaResult({netting: compute_cva_dva(exposure.deflated_profiles[netting], row)
                            for netting, row in credits.items()})
