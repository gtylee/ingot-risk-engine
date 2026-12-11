"""Common-draw scenario repricing and finite differences for XVA components.

This module owns sensitivity orchestration only. A caller must rebuild the
market, calibration, pathwise marks and any configured MPOR closeout for each
factor state, then return the resulting XVA values here. It does not implement
market shocks, collateral or closeout economics.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from ingot.risk_factors import BuiltNodeKey, QuoteKey, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class XvaEntity:
    """A netting-set or trade row in the source XVA report."""

    netting_set_id: str
    trade_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.netting_set_id, str) or not self.netting_set_id.strip():
            raise ValueError("XVA sensitivity netting-set identity is required")
        if self.trade_id is not None and (
                not isinstance(self.trade_id, str) or not self.trade_id.strip()):
            raise ValueError("XVA sensitivity trade identity must be non-empty when present")


@dataclass(frozen=True, slots=True)
class XvaScenarioValuation:
    """One fully rebuilt and repriced XVA state using a common path sample.

    ``draws_id`` identifies the ordered random draws used to generate the
    scenario cube. It must remain equal across base and bumped states even
    when the calibrated model and resulting path values change.
    """

    valuation_id: str
    draws_id: str
    path_ids: tuple[int | str, ...]
    reporting_currency: str
    values: Mapping[XvaEntity, Mapping[str, float | None]]

    def __post_init__(self) -> None:
        if not isinstance(self.valuation_id, str) or not self.valuation_id.strip():
            raise ValueError("XVA scenario valuation identity is required")
        if not isinstance(self.draws_id, str) or not self.draws_id.strip():
            raise ValueError("XVA scenario common-draw identity is required")
        paths = tuple(self.path_ids)
        if not paths or len(set(paths)) != len(paths):
            raise ValueError("XVA scenario requires unique ordered path identities")
        currency = self.reporting_currency.upper() if isinstance(self.reporting_currency, str) else ""
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("XVA reporting currency must be an explicit three-letter code")
        if not isinstance(self.values, Mapping) or not self.values:
            raise ValueError("XVA scenario must provide computed entity values")
        frozen = {}
        for entity, components in self.values.items():
            if not isinstance(entity, XvaEntity) or not isinstance(components, Mapping) or not components:
                raise ValueError("XVA scenario values require typed entities and named components")
            row = {}
            for name, value in components.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("XVA component names must be non-empty")
                if value is not None and (isinstance(value, bool) or not isfinite(float(value))):
                    raise ValueError("computed XVA component values must be finite or explicitly absent")
                row[name] = None if value is None else float(value)
            frozen[entity] = MappingProxyType(row)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "reporting_currency", currency)
        object.__setattr__(self, "values", MappingProxyType(frozen))


@dataclass(frozen=True, slots=True)
class XvaSensitivityRow:
    entity: XvaEntity
    component: str
    base_value: float | None
    delta_pnl: float | None
    gamma_pnl: float | None
    actual_shift: float
    target_shift: float


@dataclass(frozen=True, slots=True)
class XvaSensitivityScenario:
    factor: RiskFactorKey | None
    direction: str
    factor_values: Mapping[RiskFactorKey, float]
    valuation_id: str


@dataclass(frozen=True, slots=True)
class XvaSensitivityResult:
    reporting_currency: str
    common_draws_id: str
    path_ids: tuple[int | str, ...]
    rows: tuple[XvaSensitivityRow, ...]
    scenarios: tuple[XvaSensitivityScenario, ...]


def reprice_xva_sensitivities(
    *,
    shifts: Sequence[ResolvedShift],
    base_values: Mapping[RiskFactorKey, float],
    compute_gamma: bool,
    evaluate: Callable[[Mapping[RiskFactorKey, float]], XvaScenarioValuation],
) -> XvaSensitivityResult:
    """Rebuild and reprice XVA for each requested one-factor state.

    The evaluator owns the full source-bound economic route: factor binding,
    market/model rebuilding, common-draw simulation, product marks, collateral
    and closeout. This function checks path-sample lineage and computes only
    ORE-style factor delta/gamma P&L. FX paths or calibration are never
    silently frozen by this orchestration.
    """
    specs = tuple(shifts)
    base = dict(base_values)
    if (not isinstance(compute_gamma, bool) or not callable(evaluate) or not specs
            or any(not isinstance(spec, ResolvedShift) for spec in specs)
            or len({spec.key for spec in specs}) != len(specs)):
        raise UnsupportedSensitivityError("explicit XVA sensitivity shifts, gamma flag and evaluator required")
    if (not base or any(not isinstance(key, RiskFactorKey) or isinstance(value, bool)
                        or not isinstance(value, (int, float)) or not isfinite(value)
                        for key, value in base.items())):
        raise UnsupportedSensitivityError("XVA sensitivity requires finite semantic base factors")
    if any(key.kind == "FX_SPOT" and value <= 0 for key, value in base.items()):
        raise UnsupportedSensitivityError("XVA FX spot base quotes must be positive")
    actual: dict[RiskFactorKey, float] = {}
    target: dict[RiskFactorKey, float] = {}
    for spec in specs:
        source_supported = isinstance(spec.source_key, QuoteKey) or (
            spec.key.kind in {"DISCOUNT_CURVE", "INDEX_CURVE", "FX_SPOT", "FX_VOLATILITY",
                              "SWAPTION_VOLATILITY", "SURVIVAL_PROBABILITY"}
            and isinstance(spec.source_key, BuiltNodeKey))
        if (spec.key not in base or not source_supported
                or spec.kind not in {"absolute", "relative"}
                or spec.scheme not in {"forward", "backward", "central"}):
            raise UnsupportedSensitivityError("XVA shift must resolve to a supported configured source factor")
        size = spec.size * (base[spec.key] if spec.kind == "relative" else 1.0)
        target_size = size if spec.target_size is None else float(spec.target_size)
        if (not isfinite(size) or size <= 0 or not isfinite(target_size) or target_size <= 0
                or not isfinite(base[spec.key] + size)
                or spec.key.kind == "FX_SPOT" and
                (base[spec.key] + size <= 0 or base[spec.key] - size <= 0 and
                 (compute_gamma or spec.scheme != "forward"))):
            raise UnsupportedSensitivityError("XVA factor bump or target size is outside its valid range")
        actual[spec.key], target[spec.key] = size, target_size

    scenario_rows: list[XvaSensitivityScenario] = []
    valuation_by_state: dict[tuple[RiskFactorKey | None, str], XvaScenarioValuation] = {}
    contract: tuple[str, str, tuple[int | str, ...], frozenset[XvaEntity], Mapping[XvaEntity, frozenset[str]]] | None = None

    def price(key: RiskFactorKey | None, direction: str,
              factor_values: Mapping[RiskFactorKey, float]) -> XvaScenarioValuation:
        nonlocal contract
        frozen = MappingProxyType(dict(factor_values))
        result = evaluate(frozen)
        if not isinstance(result, XvaScenarioValuation):
            raise TypeError("XVA sensitivity evaluator must return XvaScenarioValuation")
        layout = (result.reporting_currency, result.draws_id, result.path_ids,
                  frozenset(result.values),
                  MappingProxyType({entity: frozenset(row) for entity, row in result.values.items()}))
        if contract is None:
            contract = layout
        elif (layout[0] != contract[0] or layout[1] != contract[1] or layout[2] != contract[2]
              or layout[3] != contract[3] or dict(layout[4]) != dict(contract[4])):
            raise UnsupportedSensitivityError(
                "XVA factor state changed reporting currency, common draws, path order, entities or components")
        valuation_by_state[(key, direction)] = result
        scenario_rows.append(XvaSensitivityScenario(key, direction, frozen, result.valuation_id))
        return result

    base_result = price(None, "base", base)
    for spec in specs:
        key = spec.key
        up = dict(base)
        up[key] += actual[key]
        price(key, "up", up)
        if compute_gamma or spec.scheme != "forward":
            down = dict(base)
            down[key] -= actual[key]
            price(key, "down", down)

    rows: list[XvaSensitivityRow] = []
    for spec in specs:
        key, size, scale = spec.key, actual[spec.key], target[spec.key] / actual[spec.key]
        up_result = valuation_by_state[(key, "up")]
        down_result = valuation_by_state.get((key, "down"))
        for entity, base_components in base_result.values.items():
            for component, base_value in base_components.items():
                up_value = up_result.values[entity][component]
                down_value = down_result.values[entity][component] if down_result else None
                if base_value is None:
                    if up_value is not None or down_value is not None:
                        raise UnsupportedSensitivityError("XVA component availability changed under a factor bump")
                    delta = gamma = None
                else:
                    if up_value is None or (spec.scheme != "forward" and down_value is None):
                        raise UnsupportedSensitivityError("computed XVA component disappeared under a factor bump")
                    if spec.scheme == "forward":
                        delta = (up_value - base_value) * scale
                    elif spec.scheme == "backward":
                        assert down_value is not None
                        delta = (base_value - down_value) * scale
                    else:
                        assert down_value is not None
                        delta = ((up_value - down_value) / 2.0) * scale
                    gamma = (None if not compute_gamma else
                             (up_value - 2.0 * base_value + down_value) * scale * scale)
                rows.append(XvaSensitivityRow(entity, component, base_value, delta, gamma, size,
                                              target[spec.key]))
    assert contract is not None
    return XvaSensitivityResult(contract[0], contract[1], contract[2], tuple(rows),
                                 tuple(scenario_rows))


__all__ = ["XvaEntity", "XvaScenarioValuation", "XvaSensitivityResult",
           "XvaSensitivityRow", "XvaSensitivityScenario", "reprice_xva_sensitivities"]
