"""Typed, digest-bound selection of ORE sensitivity curve interpolation."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Literal
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.sensitivity.types import UnsupportedSensitivityError


class LinearZeroPolicy(str, Enum):
    """Explicit permission for the bounded rates-only LinearZero lane."""

    FAIL_CLOSED = "fail-closed"
    RATES_ONLY_GRID_BOUNDED = "rates-only-grid-bounded"


@dataclass(frozen=True, slots=True)
class ORESensitivityCurveSelection:
    """Interpolation selected from one exact simulation-market source."""

    source_sha256: str
    interpolation: Literal["LogLinear", "LinearZero"]
    extrapolation: Literal["FlatFwd"]
    linear_zero_policy: LinearZeroPolicy

    def __post_init__(self) -> None:
        if (len(self.source_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.source_sha256)
                or self.interpolation not in {"LogLinear", "LinearZero"}
                or self.extrapolation != "FlatFwd"
                or (self.interpolation == "LinearZero"
                    and self.linear_zero_policy != LinearZeroPolicy.RATES_ONLY_GRID_BOUNDED)):
            raise ValueError("invalid ORE sensitivity curve selection")


def _periods(value: str, label: str) -> tuple[tuple[str, ql.Period], ...]:
    result = []
    for item in value.split(","):
        tenor = item.strip()
        if not tenor:
            continue
        try:
            period = ql.Period(tenor)
        except RuntimeError as exc:
            raise UnsupportedSensitivityError(f"invalid ORE {label} tenor {tenor!r}") from exc
        if period.length() <= 0:
            raise UnsupportedSensitivityError(f"ORE {label} tenor must be positive")
        result.append((tenor, period))
    if not result or len({name for name, _period in result}) != len(result):
        raise UnsupportedSensitivityError(f"ORE {label} tenors must be non-empty and unique")
    return tuple(result)


def read_ore_sensitivity_curve_settings(simulation_xml: Path):
    """Read the source grid and interpolation/extrapolation selection."""
    try:
        root = ET.parse(simulation_xml).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedSensitivityError("ORE sensitivity simulation market cannot be read") from exc
    if root.tag != "Simulation":
        raise UnsupportedSensitivityError("ORE sensitivity market input must be a Simulation document")
    nodes = root.findall("./Market/YieldCurves/Configuration")
    if not nodes:
        raise UnsupportedSensitivityError("ORE sensitivity market has no yield-curve grid")
    by_curve: dict[str, tuple[tuple[str, ql.Period], ...]] = {}
    defaults: tuple[tuple[str, ql.Period], ...] | None = None
    interpolation, extrapolation = "LogLinear", "FlatFwd"
    for node in nodes:
        key = (node.get("curve") or "").strip()
        tenor_nodes = node.findall("./Tenors")
        if len(tenor_nodes) > 1:
            raise UnsupportedSensitivityError("duplicate ORE curve grid Tenors elements")
        if not key:
            # Pinned ORE calls getChildrenValuesAsPeriods(child, "Tenors", true)
            # for every default Configuration, even when the block only updates
            # the global interpolation or extrapolation. Do not carry a previous
            # block's grid across this boundary.
            if not tenor_nodes:
                raise UnsupportedSensitivityError(
                    "each default ORE simulation curve configuration requires Tenors")
            defaults = _periods(tenor_nodes[0].text or "", "simulation-market")
            interpolation = (node.findtext("./Interpolation") or interpolation).strip()
            extrapolation = (node.findtext("./Extrapolation") or extrapolation).strip()
        elif tenor_nodes:
            parsed = _periods(tenor_nodes[0].text or "", "simulation-market")
            if key in by_curve:
                raise UnsupportedSensitivityError(f"duplicate ORE curve grid for {key!r}")
            by_curve[key] = parsed
    if interpolation not in {"LogLinear", "LinearZero"}:
        raise UnsupportedSensitivityError(
            f"ORE sensitivity curve interpolation {interpolation!r} is unsupported")
    if extrapolation.casefold() in {"y", "yes", "true", "1", "n", "no", "false", "0"}:
        extrapolation = "FlatFwd"
    if extrapolation != "FlatFwd":
        raise UnsupportedSensitivityError(
            f"ORE sensitivity curve extrapolation {extrapolation!r} is outside this raw risk slice")
    if defaults is None and not by_curve:
        raise UnsupportedSensitivityError("ORE sensitivity market has no usable yield-curve tenors")
    indices = tuple((node.text or "").strip() for node in root.findall("./Market/Indices/Index")
                    if (node.text or "").strip())
    if len(indices) != len(set(indices)):
        raise UnsupportedSensitivityError("ORE simulation market has duplicate index names")
    return by_curve, defaults or (), interpolation, extrapolation, indices


def select_ore_sensitivity_curve(
    simulation_xml: Path, *,
    linear_zero_policy: LinearZeroPolicy = LinearZeroPolicy.FAIL_CLOSED,
) -> ORESensitivityCurveSelection:
    """Bind the configured interpolation to its selected source bytes."""
    if not isinstance(linear_zero_policy, LinearZeroPolicy):
        raise UnsupportedSensitivityError("ORE sensitivity needs a typed LinearZero policy")
    path = Path(simulation_xml)
    _by_curve, _defaults, interpolation, extrapolation, _indices = read_ore_sensitivity_curve_settings(path)
    if interpolation == "LinearZero" and linear_zero_policy != LinearZeroPolicy.RATES_ONLY_GRID_BOUNDED:
        raise UnsupportedSensitivityError(
            "ORE sensitivity LinearZero requires the explicitly selected rates-only grid-bounded route")
    return ORESensitivityCurveSelection(
        sha256(path.read_bytes()).hexdigest(), interpolation, extrapolation,
        linear_zero_policy if interpolation == "LinearZero" else LinearZeroPolicy.FAIL_CLOSED)


__all__ = ["LinearZeroPolicy", "ORESensitivityCurveSelection", "read_ore_sensitivity_curve_settings",
           "select_ore_sensitivity_curve"]
