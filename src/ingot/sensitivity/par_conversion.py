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
from typing import Callable, Literal, Mapping, Protocol

import numpy as np

from ingot.risk_factors import BuiltNodeKey, RiskFactorKey, RiskFactorRegistry


class ParConversionError(ValueError):
    """The bounded conversion is ambiguous, ill-conditioned, or unsupported."""


class _SelectedMarketObject(Protocol):
    values: Mapping[str, str]


class _SelectedMarketRole(Protocol):
    role: str
    requested_configuration: str
    selected_configuration: str
    objects: Mapping[str, _SelectedMarketObject]


def _market_role_identity(market: _SelectedMarketRole) -> tuple[str, str, str]:
    values = (getattr(market, "role", None), getattr(market, "requested_configuration", None),
              getattr(market, "selected_configuration", None))
    if (any(not isinstance(value, str) or not value.strip() for value in values)
            or not isinstance(getattr(market, "objects", None), Mapping)):
        raise ParConversionError("resolved selected market role and configuration are required")
    return values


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


def _selected_curve_id(market: _SelectedMarketRole, key: RiskFactorKey) -> str:
    """Resolve a semantic factor's curve ID from one selected market role."""
    _market_role_identity(market)
    if key.kind == "DISCOUNT_CURVE":
        section, source_key, currency = "DiscountingCurves", key.qualifier, key.qualifier
    elif key.kind == "INDEX_CURVE":
        section = "IndexForwardingCurves"
        source_key = key.qualifier
        currency = key.qualifier.split("-", 1)[0]
    else:
        raise ParConversionError("par conversion supports only discount and index curves")
    try:
        selected = market.objects[section]
        if not isinstance(selected.values, Mapping):
            raise ParConversionError("selected market curve mapping is malformed")
        if any(not isinstance(name, str) or not isinstance(value, str)
               for name, value in selected.values.items()):
            raise ParConversionError("selected market curve mapping is malformed")
        matches = [value for name, value in selected.values.items()
                   if name.upper() == source_key.upper()]
    except (KeyError, AttributeError) as exc:
        raise ParConversionError("selected market lacks the required curve role mapping") from exc
    if len(matches) != 1:
        raise ParConversionError("selected market role must resolve exactly one curve for each factor")
    reference = matches[0]
    parts = reference.split("/")
    if (len(parts) != 3 or any(not part or part != part.strip() for part in parts)
            or parts[0].upper() != "YIELD" or parts[1].upper() != currency):
        raise ParConversionError("selected market curve reference has unsupported role or currency")
    return parts[2]


def _validate_node_source(key: RiskFactorKey, definition, selected_curve_id: str) -> None:
    tenor = _node_bucket(key)
    currency = key.qualifier if key.kind == "DISCOUNT_CURVE" else definition.currency
    if (not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency)
            or definition.currency != currency
            or key.kind == "INDEX_CURVE" and not key.qualifier.startswith(f"{currency}-")
            or definition.representation != "zero_rate" or definition.unit != "decimal"
            or definition.domain != "interest_rate" or not isinstance(definition.source_key, BuiltNodeKey)):
        raise ParConversionError("unsupported node representation, source role, currency, or unit")
    source = definition.source_key.value
    parts = source.split(":")
    if len(parts) == 3 and parts[0] == "node" and parts[1] and parts[2].upper() == tenor.upper():
        curve_id = parts[1]
    else:
        # MarketRisk registry retains both the built curve ID and its
        # selected discount/index role, unlike the simple generic node ID.
        parts = source.split("/")
        kind = "discount-curve" if key.kind == "DISCOUNT_CURVE" else "index-curve"
        if (len(parts) != 4 or parts[0] != kind or not parts[1]
                or parts[2] != key.qualifier or parts[3] != tenor):
            raise ParConversionError(
                "unsupported node representation: source must identify a built curve and semantic bucket")
        curve_id = parts[1]
    if curve_id != selected_curve_id:
        raise ParConversionError(
            "built node source curve ID differs from the selected market role or semantic bucket")


@dataclass(frozen=True, slots=True)
class ParJacobian:
    raw_keys: tuple[RiskFactorKey, ...]
    par_keys: tuple[RiskFactorKey, ...]
    values: tuple[tuple[float, ...], ...]  # rows raw, columns par
    selected_market_role: str
    requested_configuration: str
    selected_configuration: str
    selected_curve_ids: tuple[str, ...]  # one selected ID per raw axis
    unit: str = "decimal_rate_per_decimal_rate"

    def __post_init__(self) -> None:
        raw, par = self.raw_keys, self.par_keys
        if (not raw or len(raw) != len(par) or len(set(raw)) != len(raw)
                or len(set(par)) != len(par) or self.unit != "decimal_rate_per_decimal_rate"
                or any(not isinstance(value, str) or not value.strip()
                       for value in (self.selected_market_role, self.requested_configuration,
                                     self.selected_configuration))
                or len(self.selected_curve_ids) != len(raw)
                or any(not isinstance(value, str) or not value.strip()
                       for value in self.selected_curve_ids)):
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
                         registry: RiskFactorRegistry, *,
                         selected_market: _SelectedMarketRole,
                         difference_scheme: Literal["central", "forward"] = "central") -> ParJacobian:
    """Bump immutable node values and rebuild par instruments per state.

    Native ORE uses one-sided UP shifts; central remains available for
    independent analytic Jacobian checks.

    The callback must price each par instrument from newly built curves/handles.
    It receives a fresh node mapping for every call. This function never treats
    a market quote as a built node or caches a live QuantLib object.
    """
    if difference_scheme not in {"central", "forward"}:
        raise ParConversionError("unsupported par Jacobian difference scheme")
    raw_keys = tuple(raw_nodes)
    if (not raw_keys or set(raw_keys) != set(par_keys) or set(node_shifts) != set(raw_keys)
            or len(raw_keys) != len(set(raw_keys)) or len(par_keys) != len(set(par_keys))):
        raise ParConversionError("raw and par node key sets must be equal and shifts complete")
    for key in raw_keys:
        _node_bucket(key)
    selected_curve_ids = tuple(_selected_curve_id(selected_market, key) for key in raw_keys)
    for key, curve_id in zip(raw_keys, selected_curve_ids):
        try:
            definition = registry.resolve(key)
        except (KeyError, ValueError) as exc:
            raise ParConversionError("built node is missing from the source-configured registry") from exc
        _validate_node_source(key, definition, curve_id)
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
    base_quotes = evaluate(raw_nodes) if difference_scheme == "forward" else None
    for key in raw_keys:
        up, down = dict(raw_nodes), dict(raw_nodes)
        up[key] += node_shifts[key]
        down[key] -= node_shifts[key]
        up_quotes = evaluate(up)
        if difference_scheme == "forward":
            reference = base_quotes
            divisor = node_shifts[key]
        else:
            reference = evaluate(down)
            divisor = 2 * node_shifts[key]
        assert reference is not None
        rows.append(tuple((up_quotes[par] - reference[par]) / divisor
                          for par in par_keys))
    return ParJacobian(raw_keys, par_keys, tuple(rows), selected_market.role,
                       selected_market.requested_configuration,
                       selected_market.selected_configuration, selected_curve_ids)


def convert_zero_to_par(jacobian: ParJacobian, registry: RiskFactorRegistry,
                        zero_pnl: Mapping[RiskFactorKey, float],
                        raw_shifts: Mapping[RiskFactorKey, float],
                        par_shifts: Mapping[RiskFactorKey, float],
                        *, selected_market: _SelectedMarketRole,
                        max_condition: float = 1e10) -> dict[RiskFactorKey, float]:
    """Return par-shift P&L using a rank-checked linear solve.

    Inputs and output are first-order P&L in the same pricing currency.
    Raw/par shifts are positive decimal rate amounts, not basis-point counts.
    """
    if not isinstance(jacobian, ParJacobian) or not isinstance(registry, RiskFactorRegistry):
        raise ParConversionError("typed Jacobian and registry required")
    if (set(zero_pnl) != set(jacobian.raw_keys) or set(raw_shifts) != set(jacobian.raw_keys)
            or set(par_shifts) != set(jacobian.par_keys)):
        raise ParConversionError("P&L and shift keys must exactly match Jacobian axes")
    if ((jacobian.selected_market_role, jacobian.requested_configuration,
         jacobian.selected_configuration) != _market_role_identity(selected_market)):
        raise ParConversionError("resolved market role or configuration differs from the Jacobian")
    selected_ids = dict(zip(jacobian.raw_keys, jacobian.selected_curve_ids))
    for key in (*jacobian.raw_keys, *jacobian.par_keys):
        curve_id = _selected_curve_id(selected_market, key)
        if selected_ids[key] != curve_id:
            raise ParConversionError("selected market curve ID differs from the Jacobian")
        try:
            definition = registry.resolve(key)
        except (KeyError, ValueError) as exc:
            raise ParConversionError("par conversion factor is missing from the source-configured registry") from exc
        _validate_node_source(key, definition, curve_id)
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
