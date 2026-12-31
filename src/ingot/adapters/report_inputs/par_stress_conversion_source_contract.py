"""Source guards for the narrow public par-stress conversion route."""
from __future__ import annotations

from math import isfinite
from xml.etree import ElementTree as ET

from ingot.errors import UnsupportedInputError


_NATIVE_DEFAULT_ACCURACY = 1e-8
_PROVEN_SOLVER_ACCURACY = 1e-9


def solver_accuracy(analytic: ET.Element) -> float:
    """Read accuracy without discarding a caller's valid but unsupported value.

    Pinned ORE defaults its Brent x-accuracy to 1e-8. The candidate retains
    the stricter 1e-9 setting used by the checked 74-row numerical control;
    that tighter setting is intentionally kept for omitted accuracy. An
    explicit accuracy is accepted only when it is exactly represented by the
    current solver path.
    """
    for unsupported in ("lowerBound", "upperBound"):
        if analytic.findall(f"./Parameter[@name='{unsupported}']"):
            raise UnsupportedInputError(f"parStressConversion does not represent the {unsupported} parameter")
    nodes = analytic.findall("./Parameter[@name='accuracy']")
    if len(nodes) > 1:
        raise UnsupportedInputError("parStressConversion accuracy parameter is duplicated")
    if not nodes:
        return _PROVEN_SOLVER_ACCURACY
    node = nodes[0]
    if set(node.attrib) != {"name"} or len(node):
        raise UnsupportedInputError("parStressConversion accuracy parameter is malformed")
    try:
        value = float((node.text or "").strip())
    except (ValueError, OverflowError) as exc:
        raise UnsupportedInputError("parStressConversion accuracy must be finite and positive") from exc
    if not isfinite(value) or value <= 0.0:
        raise UnsupportedInputError("parStressConversion accuracy must be finite and positive")
    if value != _PROVEN_SOLVER_ACCURACY:
        raise UnsupportedInputError(
            "parStressConversion explicit accuracy differs from the proven 1e-9 solver setting")
    return _PROVEN_SOLVER_ACCURACY


__all__ = ["simulation_curve_source", "solver_accuracy", "_NATIVE_DEFAULT_ACCURACY"]
