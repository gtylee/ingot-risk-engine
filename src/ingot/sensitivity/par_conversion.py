"""Bounded zero-to-par first-order conversion with explicit semantic axes.

Pinned ORE ParSensitivityConverter stores J[raw, par] = d(par quote)/d(raw
factor), divides zero P&L by its raw shift, then applies the inverse of that
stored transposed Jacobian and par shift sizes. We solve J x = raw derivatives
without forming an inverse.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import re
from typing import Callable, Mapping

import numpy as np

from ingot.risk_factors import BuiltNodeKey, RiskFactorKey, RiskFactorRegistry


class ParConversionError(ValueError):
    """The bounded conversion is ambiguous, ill-conditioned, or unsupported."""


def _node_bucket(key: RiskFactorKey) -> str:
    coordinates = dict(key.coordinate)
    coordinate_names = {"tenor", "pillar"} if key.kind == "DISCOUNT_CURVE" else {"tenor"}
    if (key.kind not in {"DISCOUNT_CURVE", "INDEX_CURVE"} or len(coordinates) != 1
            or set(coordinates) - coordinate_names
            or key.coordinate_types[0][1] != "text"):
        raise ParConversionError("unsupported built curve node kind, qualifier, or coordinate")
    tenor = next(iter(coordinates.values()))
    if (not re.fullmatch(r"[1-9][0-9]*(?:D|W|M|Y)", tenor)
            or key.kind == "DISCOUNT_CURVE" and not re.fullmatch(r"[A-Z]{3}", key.qualifier)
            or key.kind == "INDEX_CURVE" and not re.match(r"[A-Z]{3}-", key.qualifier)):
        raise ParConversionError("unsupported built curve node tenor")
    return tenor


def _validate_node_source(key: RiskFactorKey, definition) -> None:
    tenor = _node_bucket(key)
    currency = key.qualifier if key.kind == "DISCOUNT_CURVE" else definition.currency
    if (not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency)
            or definition.currency != currency
            or key.kind == "INDEX_CURVE" and not key.qualifier.startswith(f"{currency}-")
            or definition.representation != "zero_rate" or definition.unit != "decimal"
            or definition.domain != "interest_rate" or not isinstance(definition.source_key, BuiltNodeKey)):
        raise ParConversionError("unsupported node representation, source role, currency, or unit")
    parts = definition.source_key.value.split(":")
    if (len(parts) != 3 or parts[0] != "node" or not parts[1]
            or parts[2].upper() != tenor.upper()):
        raise ParConversionError(
            "unsupported node representation: source must identify the configured curve and semantic bucket")


@dataclass(frozen=True, slots=True)
class ParJacobian:
    raw_keys: tuple[RiskFactorKey, ...]
    par_keys: tuple[RiskFactorKey, ...]
    values: tuple[tuple[float, ...], ...]  # rows raw, columns par
    unit: str = "decimal_rate_per_decimal_rate"

    def __post_init__(self) -> None:
        raw, par = self.raw_keys, self.par_keys
        if (not raw or len(raw) != len(par) or len(set(raw)) != len(raw)
                or len(set(par)) != len(par) or self.unit != "decimal_rate_per_decimal_rate"
                ):
            raise ParConversionError("bounded rate axes must be nonempty, square, and unique")
        for key in (*raw, *par):
            _node_bucket(key)
        if set(raw) != set(par):
            raise ParConversionError("ORE par and raw semantic key sets must be equal")
        if len(self.values) != len(raw) or any(len(row) != len(par) for row in self.values):
            raise ParConversionError("Jacobian shape differs from declared axes")
        if any(isinstance(x, bool) or not isfinite(x) for row in self.values for x in row):
            raise ParConversionError("Jacobian entries must be finite")


def extract_par_jacobian(raw_nodes: Mapping[RiskFactorKey, float],
                         par_keys: tuple[RiskFactorKey, ...],
                         node_shifts: Mapping[RiskFactorKey, float],
                         par_quotes: Callable[[Mapping[RiskFactorKey, float]], Mapping[RiskFactorKey, float]],
                         registry: RiskFactorRegistry) -> ParJacobian:
    """Central bump immutable node values and rebuild par instruments per state.

    The callback must price each par instrument from newly built curves/handles.
    It receives a fresh node mapping for every call. This function never treats
    a market quote as a built node or caches a live QuantLib object.
    """
    raw_keys = tuple(raw_nodes)
    if (not raw_keys or set(raw_keys) != set(par_keys) or set(node_shifts) != set(raw_keys)
            or len(raw_keys) != len(set(raw_keys)) or len(par_keys) != len(set(par_keys))):
        raise ParConversionError("raw and par node key sets must be equal and shifts complete")
    for key in raw_keys:
        try:
            definition = registry.resolve(key)
        except (KeyError, ValueError) as exc:
            raise ParConversionError("built node is missing from the source-configured registry") from exc
        _validate_node_source(key, definition)
        if (isinstance(raw_nodes[key], bool) or not isfinite(raw_nodes[key])
                or isinstance(node_shifts[key], bool) or not isfinite(node_shifts[key])
                or node_shifts[key] <= 0):
            raise ParConversionError("node values must be finite and central shifts positive")

    def evaluate(nodes: Mapping[RiskFactorKey, float]) -> Mapping[RiskFactorKey, float]:
        values = dict(par_quotes(dict(nodes)))
        if set(values) != set(par_keys) or any(isinstance(v, bool) or not isfinite(v)
                                               for v in values.values()):
            raise ParConversionError("par instrument quote set must exactly match finite par keys")
        return values

    rows = []
    for key in raw_keys:
        up, down = dict(raw_nodes), dict(raw_nodes)
        up[key] += node_shifts[key]
        down[key] -= node_shifts[key]
        up_quotes, down_quotes = evaluate(up), evaluate(down)
        rows.append(tuple((up_quotes[par] - down_quotes[par]) / (2 * node_shifts[key])
                          for par in par_keys))
    return ParJacobian(raw_keys, par_keys, tuple(rows))


def convert_zero_to_par(jacobian: ParJacobian, registry: RiskFactorRegistry,
                        zero_pnl: Mapping[RiskFactorKey, float],
                        raw_shifts: Mapping[RiskFactorKey, float],
                        par_shifts: Mapping[RiskFactorKey, float],
                        *, max_condition: float = 1e10) -> dict[RiskFactorKey, float]:
    """Return par-shift P&L using a rank-checked linear solve.

    Inputs and output are first-order P&L in the same pricing currency.
    Raw/par shifts are positive decimal rate amounts, not basis-point counts.
    """
    if not isinstance(jacobian, ParJacobian) or not isinstance(registry, RiskFactorRegistry):
        raise ParConversionError("typed Jacobian and registry required")
    if (set(zero_pnl) != set(jacobian.raw_keys) or set(raw_shifts) != set(jacobian.raw_keys)
            or set(par_shifts) != set(jacobian.par_keys)):
        raise ParConversionError("P&L and shift keys must exactly match Jacobian axes")
    for key in (*jacobian.raw_keys, *jacobian.par_keys):
        try:
            definition = registry.resolve(key)
        except (KeyError, ValueError) as exc:
            raise ParConversionError("par conversion factor is missing from the source-configured registry") from exc
        _validate_node_source(key, definition)
    for values, positive in ((zero_pnl, False), (raw_shifts, True), (par_shifts, True)):
        if any(isinstance(value, bool) or not isfinite(value) or
               (positive and value <= 0) for value in values.values()):
            raise ParConversionError("P&L must be finite and shifts positive decimal rates")
    if not isfinite(max_condition) or max_condition <= 1:
        raise ParConversionError("max_condition must exceed one")
    matrix = np.asarray(jacobian.values, dtype=float)
    condition = float(np.linalg.cond(matrix))
    if not isfinite(condition) or condition > max_condition or np.linalg.matrix_rank(matrix) < len(jacobian.raw_keys):
        raise ParConversionError("Jacobian is rank deficient or ill-conditioned")
    derivatives = np.asarray([zero_pnl[k] / raw_shifts[k] for k in jacobian.raw_keys], dtype=float)
    try:
        par_derivatives = np.linalg.solve(matrix, derivatives)
    except np.linalg.LinAlgError as exc:
        raise ParConversionError("Jacobian solve failed") from exc
    output = {key: float(par_derivatives[i] * par_shifts[key])
              for i, key in enumerate(jacobian.par_keys)}
    if not all(isfinite(value) for value in output.values()):
        raise ParConversionError("converted P&L is non-finite")
    return output
