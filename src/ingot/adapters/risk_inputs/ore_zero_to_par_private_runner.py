"""Private return-value stage for the validated spreaded zero-to-par slice."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.adapters.risk_inputs.ore_zero_to_par_private import (
    PrivateParQuoteEvaluation, SpreadedParCurveRole, evaluate_private_spreaded_par_quotes,
)
from ingot.adapters.risk_inputs.ore_zero_to_par_request import PrivateZeroToParRequest
from ingot.reports.chunks import ReportContent
from ingot.reports.schema import csv_report, format_number
from ingot.sensitivity.par_instruments import RateParInstrument
from ingot.market_types import BuiltMarket


@dataclass(frozen=True, slots=True)
class PrivateZeroToParReportStage:
    """Validated in-memory report ready for a caller-owned publication plan."""

    report_name: str
    filename: str
    content: ReportContent
    row_keys: tuple[str, ...]
    source_sha256: Mapping[str, str]
    evaluation: PrivateParQuoteEvaluation

    def __post_init__(self) -> None:
        if (self.report_name != "parshifts" or not self.filename or not isinstance(self.content, str)
                or len(self.row_keys) != len(set(self.row_keys))):
            raise ValueError("private zero-to-par report stage is invalid")
        object.__setattr__(self, "source_sha256", MappingProxyType(dict(self.source_sha256)))


def run_private_zero_to_par_report(
    request: PrivateZeroToParRequest,
    instruments: Sequence[RateParInstrument],
    base_market: BuiltMarket,
    curve_roles: Sequence[SpreadedParCurveRole],
    *,
    at_par: bool,
) -> PrivateZeroToParReportStage:
    """Compute and serialize one private parshifts report without publishing.

    The key axis and output label order are derived from the bound XML. ORE's
    report schema/precision and small-shift omission threshold are preserved;
    the returned content remains owned by the caller's report-generation stage.
    """
    if not isinstance(request, PrivateZeroToParRequest):
        raise TypeError("private zero-to-par runner requires its typed XML request")
    if type(at_par) is not bool:
        raise TypeError("private zero-to-par runner requires an explicit coupon mode")
    request.verify_source_files()
    specs = tuple(instruments)
    keys = tuple(spec.key for spec in specs)
    expected = (*request.discount.keys, *request.index.keys)
    if (not specs or len(keys) != len(set(keys)) or set(keys) != set(expected)
            or len(keys) != len(expected)):
        raise ValueError("par instruments do not cover the bound discount/index axes exactly")

    expected_roles = {
        ("discount", request.discount.qualifier): request.discount,
        ("forward", request.index.qualifier): request.index,
    }
    role_map = {(item.role, item.name): item for item in curve_roles}
    if len(role_map) != len(curve_roles) or set(role_map) != set(expected_roles):
        raise ValueError("spreaded market roles do not cover the bound curve alias exactly")
    for role, axis in expected_roles.items():
        state = role_map[role].state
        if (state.curve_id != axis.source_reference or state.shift_type != axis.stress_shift_type
                or state.shifts != axis.stress_shifts):
            raise ValueError("spreaded stress values differ from the bound XML request")

    evaluation = evaluate_private_spreaded_par_quotes(
        specs, base_market, tuple(role_map.values()), at_par=at_par)
    labels = []
    ordered_rows: list[tuple[str, str, str]] = []
    for axis in (request.discount, request.index):
        ore_type = "DiscountCurve" if axis.role == "discount" else "IndexCurve"
        for index, key in enumerate(axis.keys):
            label = f"{ore_type}/{axis.qualifier}/{index}"
            if key not in evaluation.quote_shifts:
                raise ValueError("par quote result lost a bound XML factor key")
            value = evaluation.quote_shifts[key]
            # Pinned ORE omits shifts whose absolute value is at most 1e-6.
            if abs(value) > 1e-6:
                labels.append(label)
                ordered_rows.append((request.case_id, label, format_number(value, 6)))
    content = csv_report(("ScenarioLabel", "ParKey", "ParShift"), ordered_rows)
    sources = {f"input:{key}": value for key, value in request.source_sha256.items()}
    sources.update({f"market:{key}": value for key, value in request.market_source_sha256.items()})
    return PrivateZeroToParReportStage(
        "parshifts", request.par_shifts_filename, content, tuple(labels), sources, evaluation)


__all__ = ["PrivateZeroToParReportStage", "run_private_zero_to_par_report"]
