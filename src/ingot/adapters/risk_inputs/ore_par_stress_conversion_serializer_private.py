"""Private in-memory XML serializer for validated parStressConversion results."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Sequence
import xml.etree.ElementTree as ET

from ingot.adapters.risk_inputs.ore_par_stress_conversion_private import (
    PrivateParStressConversionRequest, PrivateParStressConversionStage,
)
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.stress import StressDefinitions, parse_stress_xml
from ingot.risk_factors import RiskFactorKey


_REPRICE_RESIDUAL_LIMIT = 1e-8


@dataclass(frozen=True, slots=True)
class PrivateParStressSerializedResult:
    """Serialized content and explicit source-axis coverage, without file I/O."""

    content: str
    scenario_label: str
    discount_keys: tuple[RiskFactorKey, ...]
    index_keys: tuple[RiskFactorKey, ...]
    helper_tenors: tuple[str, ...]
    definitions: StressDefinitions

    def __post_init__(self) -> None:
        if (not self.content or not self.scenario_label or not self.discount_keys
                or len(self.discount_keys) != len(self.index_keys)
                or len(self.helper_tenors) != len(self.discount_keys)):
            raise ValueError("private par-stress serialized coverage is incomplete")


def _text(parent: ET.Element, tag: str, value: str) -> None:
    ET.SubElement(parent, tag).text = value


def _axis(parent: ET.Element, tag: str, qualifier_name: str, qualifier: str,
          tenors: Sequence[str], values: Sequence[float]) -> None:
    group = ET.SubElement(parent, tag)
    axis = ET.SubElement(group, tag[:-1], {qualifier_name: qualifier})
    _text(axis, "ShiftType", "Absolute")
    _text(axis, "Shifts", ", ".join(format(value, ".17g") for value in values))
    _text(axis, "ShiftTenors", ", ".join(tenors))


def render_converted_par_stress(label: str, *axes) -> str:
    """Format already solved zero shocks, retaining each axis's own tenor grid."""
    root = ET.Element("StressTesting")
    _text(root, "UseSpreadedTermStructures", "true")
    case = ET.SubElement(root, "StressTest", {"id": label})
    flags = ET.SubElement(case, "ParShifts")
    _text(flags, "IRCurves", "false")
    _text(flags, "CapFloorVolatilities", "false")
    _text(flags, "SurvivalProbability", "false")
    for axis in axes:
        _axis(case, *axis)
    ET.indent(root, space="\t")
    return ET.tostring(root, encoding="unicode")


def serialize_private_par_stress_conversion(
    request: PrivateParStressConversionRequest,
    stage: PrivateParStressConversionStage,
    *, asof: date,
) -> PrivateParStressSerializedResult:
    """Serialize native result semantics in memory and validate by rereading.

    This deliberately does not write ``request.output_filename``. Both curve
    axes are emitted in source order with the ORE helper pillar offsets as
    day-based tenors. Candidate repricing must pass the unchanged private
    1e-8 absolute par residual gate before serialization.
    """
    if not isinstance(request, PrivateParStressConversionRequest):
        raise TypeError("private serializer requires a typed par-stress request")
    if not isinstance(stage, PrivateParStressConversionStage):
        raise TypeError("private serializer requires a computed conversion stage")
    request.verify_source_files()
    if stage.scenario_label != request.scenario_label:
        raise UnsupportedInputError("private stage scenario label differs from its bound source")
    discount_keys, index_keys = request.helper_keys, request.index_helper_keys
    expected_keys = set((*discount_keys, *index_keys))
    if (set(stage.zero_shifts) != expected_keys
            or set(stage.recomputed_par_quotes) != expected_keys
            or set(stage.target_par_quotes) != expected_keys
            or set(stage.helper_pillar_dates) != expected_keys):
        raise UnsupportedInputError("private stage does not cover both complete bound helper axes")
    residuals = tuple(abs(stage.recomputed_par_quotes[key] - stage.target_par_quotes[key])
                      for key in expected_keys)
    if not residuals or any(not isfinite(value) or value > _REPRICE_RESIDUAL_LIMIT for value in residuals):
        raise UnsupportedInputError("private stage failed its absolute par repricing gate")
    discount_dates = tuple(stage.helper_pillar_dates[key] for key in discount_keys)
    index_dates = tuple(stage.helper_pillar_dates[key] for key in index_keys)
    if discount_dates != index_dates:
        raise UnsupportedInputError("private discount/index helper pillar dates differ")
    day_offsets = tuple((pillar - asof).days for pillar in discount_dates)
    if (not day_offsets or any(days <= 0 for days in day_offsets)
            or any(right <= left for left, right in zip(day_offsets, day_offsets[1:]))):
        raise UnsupportedInputError("private helper pillar dates are not strictly ordered after as-of")
    tenors = tuple(f"{days}D" for days in day_offsets)
    discount_values = tuple(stage.zero_shifts[key] for key in discount_keys)
    index_values = tuple(stage.zero_shifts[key] for key in index_keys)
    if any(not isfinite(value) for value in (*discount_values, *index_values)):
        raise UnsupportedInputError("private zero shifts contain a non-finite value")

    content = render_converted_par_stress(
        request.scenario_label,
        ("DiscountCurves", "ccy", request.discount_qualifier, tenors, discount_values),
        ("IndexCurves", "index", request.index_qualifier, tenors, index_values))
    try:
        definitions = parse_stress_xml(content)
    except ValueError as exc:
        raise UnsupportedInputError(f"private serialized stress could not be reread: {exc}") from exc
    if (len(definitions.cases) != 1 or definitions.cases[0].name != request.scenario_label
            or len(definitions.cases[0].shifts) != 2
            or any(item.shift_type != "Absolute" for item in definitions.cases[0].shifts)):
        raise UnsupportedInputError("private serialized stress failed round-trip coverage validation")
    parsed = {(item.family, item.qualifier): item for item in definitions.cases[0].shifts}
    if (parsed[("DiscountCurves", request.discount_qualifier)].tenors != tenors
            or parsed[("IndexCurves", request.index_qualifier)].tenors != tenors
            or parsed[("DiscountCurves", request.discount_qualifier)].values != discount_values
            or parsed[("IndexCurves", request.index_qualifier)].values != index_values):
        raise UnsupportedInputError("private serialized stress changed an axis, tenor or value")
    return PrivateParStressSerializedResult(
        content, request.scenario_label, discount_keys, index_keys, tenors, definitions)


__all__ = ["PrivateParStressSerializedResult", "serialize_private_par_stress_conversion"]
