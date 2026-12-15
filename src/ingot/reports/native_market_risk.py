"""Source-agnostic native sensitivity, scenario, and par conversion reports."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain
from types import MappingProxyType
from math import isfinite
from typing import Iterable, Mapping, Protocol

import numpy as np

from ingot.reports.schema import currency, csv_report, format_number, name
from ingot.risk_factors import OREFactorLabel, RiskFactorKey
from ingot.sensitivity.repricing import RepricingResult
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class NativeRateFxTradeRisk:
    trade_id: str
    trade_currency: str
    base_to_trade: float
    result: RepricingResult
    par_deltas: Mapping[RiskFactorKey, float]
    # Native can publish zero as a sentinel for an unavailable shift-size
    # description even when the actual semantic applied shift is positive.
    reported_shift_overrides: Mapping[RiskFactorKey, float] = field(default_factory=dict)
    # Conversion can create exposure on source dependency axes that had
    # no raw trade-level sensitivity; retain those explicit axis identities.
    par_shifts: tuple[ResolvedShift, ...] | None = None

    def __post_init__(self):
        name(self.trade_id, "risk trade ID")
        currency(self.trade_currency)
        if not isfinite(self.base_to_trade) or self.base_to_trade <= 0:
            raise ValueError("trade currency conversion must be positive and finite")
        raw_keys = {f.shift.key for f in self.result.factors}
        par_keys = raw_keys if self.par_shifts is None else {s.key for s in self.par_shifts}
        if (self.par_shifts is not None and len(par_keys) != len(self.par_shifts)
                or set(self.par_deltas) != par_keys
                or any(not isfinite(v) for v in self.par_deltas.values())):
            raise ValueError("par P&L must contain exactly the explicit par risk axes")
        if self.par_shifts is not None and any(
                shift.key not in raw_keys and shift.kind == "relative" and shift.target_size is None
                for shift in self.par_shifts):
            raise ValueError("par-only relative axes require an explicit target shift")
        overrides = dict(self.reported_shift_overrides)
        if set(overrides) - (raw_keys | par_keys) or any(not isfinite(v) or v < 0 for v in overrides.values()):
            raise ValueError("published shift overrides must be finite selected-factor values")
        object.__setattr__(self, "reported_shift_overrides", MappingProxyType(overrides))



def _label(shift: ResolvedShift, *, bucket: bool = True) -> str:
    value = f"{shift.label.ore_type}/{shift.label.name}/{shift.label.index}"
    if bucket:
        if shift.key.kind in {"FX_SPOT", "EQUITY_SPOT"}:
            coord = "spot"
        elif shift.key.kind in {"FX_VOLATILITY", "EQUITY_VOLATILITY", "OPTIONLET_VOLATILITY"}:
            expiry, strike = shift.key.coordinate_value("expiry"), shift.key.coordinate_value("strike")
            coord = f"{expiry}/{strike}" if expiry is not None and strike is not None else None
        elif shift.key.kind == "SWAPTION_VOLATILITY":
            expiry, term, strike = (shift.key.coordinate_value(v) for v in ("expiry", "term", "strike"))
            coord = f"{expiry}/{term}/{strike}" if all(v is not None for v in (expiry,term,strike)) else None
        else:
            coord = shift.key.coordinate_value("pillar") or shift.key.coordinate_value("tenor")
        if coord is None:
            raise ValueError("risk factor requires a configured bucket")
        value += f"/{coord}"
    return value


def validate_native_risk_factor_labels(shifts: Iterable[ResolvedShift]) -> None:
    """Prove semantic identity is bijective with native triplets and report labels.

    Distinct typed labels can stringify to the same native key (for example,
    integer 0 and string "0"). Check both native text forms, not merely typed
    equality or the bucket suffix. Repeated identical axes across trade and
    par scopes are valid; source identity remains the adapter's responsibility.
    """
    by_key: dict[RiskFactorKey, OREFactorLabel] = {}
    native_keys: dict[str, RiskFactorKey] = {}
    rendered_labels: dict[str, RiskFactorKey] = {}
    for shift in shifts:
        key = shift.key
        previous = by_key.setdefault(key, shift.label)
        if previous != shift.label:
            raise ValueError(f"semantic risk key maps to multiple native labels: {key}")
        for seen, value in ((native_keys, _label(shift, bucket=False)),
                            (rendered_labels, _label(shift))):
            previous_key = seen.setdefault(value, key)
            if previous_key != key:
                raise ValueError(f"native risk label collision: {value!r} maps to {previous_key} and {key}")


def _validate_trade_labels(trades: tuple[NativeRateFxTradeRisk, ...]) -> None:
    validate_native_risk_factor_labels(
        shift for trade in trades
        for shift in chain((factor.shift for factor in trade.result.factors), trade.par_shifts or ()))


def _native_number(value: float | None, precision: int) -> str:
    """Native reports suppress signed zero at the displayed precision."""
    result = format_number(value, precision)
    if value is not None and result.startswith("-") and float(result) == 0:
        return result[1:]
    return result


def _order(shift: ResolvedShift):
    ranks = {name: order for order, name in enumerate((
        "DiscountCurve", "YieldCurve", "IndexCurve", "SwaptionVolatility",
        "YieldVolatility", "OptionletVolatility", "FXSpot", "FXVolatility",
        "EquitySpot", "DividendYield", "EquityVolatility", "SurvivalProbability",
        "SurvivalWeight", "RecoveryRate", "CreditState", "CDSVolatility",
        "BaseCorrelation", "CPIIndex", "ZeroInflationCurve", "ZeroInflationCapFloorVolatility",
        "YoYInflationCurve", "YoYInflationCapFloorVolatility", "CommodityCurve",
        "CommodityVolatility", "SecuritySpread", "Correlation", "CPR"))}
    return (ranks[shift.label.ore_type], shift.label.name, shift.label.index)


def _scenario_order(shift: ResolvedShift):
    """Native scenario generator ordering differs from native factor enum."""
    kinds = (
        "DiscountCurve", "IndexCurve", "YieldCurve", "FXSpot", "EquitySpot", "DividendYield",
        "ZeroInflationCurve", "YoYInflationCurve", "YoYInflationCapFloorVolatility",
        "ZeroInflationCapFloorVolatility", "FXVolatility", "EquityVolatility", "SwaptionVolatility",
        "YieldVolatility", "OptionletVolatility", "SurvivalProbability", "CDSVolatility",
        "BaseCorrelation", "CommodityCurve", "CommodityVolatility", "SecuritySpread",
        "Correlation", "CPR", "SurvivalWeight", "RecoveryRate", "CreditState", "CPIIndex",
    )
    return kinds.index(shift.label.ore_type), shift.label.name, shift.label.index


_SENSITIVITY_COLUMNS = (
    "TradeId", "IsPar", "Factor_1", "ShiftSize_1", "Factor_2", "ShiftSize_2",
    "Currency", "Base NPV", "Delta", "Gamma", "Currency(Trade)", "Base NPV(Trade)",
    "Delta(Trade)", "Gamma(Trade)",
)
_SCENARIO_COLUMNS = (
    "TradeId", "Factor", "Up/Down", "Base NPV", "ShiftSize_1", "ShiftSize_2",
    "Scenario NPV", "Difference",
)


def render_native_rate_fx_sensitivities(
    trades: tuple[NativeRateFxTradeRisk, ...], report_currency: str, threshold: float,
    *, par: bool, output_precision: int = 0,
) -> str:
    """Serialize native 14-column risk rows; FX spot is passed through in par mode."""
    _validate_trade_labels(trades)
    ccy = currency(report_currency)
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("risk report threshold must be finite and nonnegative")
    rows = []
    for trade in sorted(trades, key=lambda t: t.trade_id):
        result = trade.result
        by_key = {factor.shift.key: factor for factor in result.factors}
        amount = lambda v: _native_number(v, max(2, output_precision))
        shift_size = lambda v: _native_number(v, max(6, output_precision))

        def append(first, size1, second, size2, delta, gamma):
            if abs(delta) <= threshold and (gamma is None or abs(gamma) <= threshold):
                return
            fx = trade.base_to_trade
            rows.append((trade.trade_id, str(par).lower(), first, shift_size(size1),
                         second, shift_size(size2), ccy, amount(result.base_npv),
                         amount(delta), amount(gamma), trade.trade_currency,
                         amount(result.base_npv * fx), amount(delta * fx),
                         amount(None if gamma is None else gamma * fx)))

        def report_shift(factor):
            return trade.reported_shift_overrides.get(factor.shift.key, factor.target_shift)

        if par and trade.par_shifts is not None:
            for shift in sorted(trade.par_shifts, key=_order):
                factor = by_key.get(shift.key)
                size = (factor.target_shift if factor is not None else
                        shift.target_size if shift.target_size is not None else shift.size)
                append(_label(shift), trade.reported_shift_overrides.get(shift.key, size), "", 0.,
                       trade.par_deltas[shift.key], None)
        else:
            for factor in sorted(result.factors, key=lambda f: _order(f.shift)):
                append(_label(factor.shift), report_shift(factor), "", 0.,
                       trade.par_deltas[factor.shift.key] if par else factor.delta_pnl,
                       None if par else factor.gamma_pnl)
        if not par:
            pairs = []
            for cross in result.crosses:
                first, second = sorted((by_key[key] for key in cross.factors),
                                       key=lambda f: _order(f.shift))
                pairs.append((first, second, cross.cross_gamma_pnl))
            for first, second, gamma in sorted(pairs, key=lambda p: (_order(p[0].shift), _order(p[1].shift))):
                append(_label(first.shift), report_shift(first), _label(second.shift),
                       report_shift(second), 0., gamma)
    return csv_report(_SENSITIVITY_COLUMNS, rows)


def render_native_rate_fx_scenarios(
    trades: tuple[NativeRateFxTradeRisk, ...], threshold: float,
) -> str:
    _validate_trade_labels(trades)
    rows = []
    directions = {"up": "Up", "down": "Down", "joint_up": "Cross"}
    for trade in sorted(trades, key=lambda t: t.trade_id):
        result = trade.result
        by_key = {factor.shift.key: factor for factor in result.factors}
        selected = []
        for scenario in result.scenarios:
            difference = scenario.npv - result.base_npv
            if not scenario.factors or abs(difference) <= threshold:
                continue
            factors = tuple(sorted((by_key[key] for key in scenario.factors),
                                   key=lambda f: _scenario_order(f.shift)))
            selected.append((scenario, factors, difference))
        for scenario, factors, difference in sorted(selected, key=lambda row: (
                1 if len(row[1]) == 2 else 0,
                _scenario_order(row[1][0].shift)[0], tuple(directions).index(row[0].direction),
                tuple(_scenario_order(f.shift) for f in row[1]))):
            rows.append((trade.trade_id, ":".join(_label(f.shift) for f in factors),
                         directions[scenario.direction], _native_number(result.base_npv, 2),
                         _native_number(trade.reported_shift_overrides.get(factors[0].shift.key, factors[0].actual_shift), 6),
                         _native_number(trade.reported_shift_overrides.get(factors[1].shift.key, factors[1].actual_shift)
                                        if len(factors) > 1 else None, 6),
                         _native_number(scenario.npv, 2), _native_number(difference, 2)))
    return csv_report(_SCENARIO_COLUMNS, rows)



@dataclass(frozen=True, slots=True)
class NativeRiskFactorState:
    shift: ResolvedShift
    base_value: float
    actual_shift: float
    reported_base: float
    reported_shift: float
    reported_factor: str | None = None

    def __post_init__(self):
        if (any(not isfinite(v) for v in (self.base_value, self.actual_shift, self.reported_base,
                                           self.reported_shift))
                or self.actual_shift <= 0 or self.reported_shift < 0):
            raise ValueError("invalid native factor configuration state")
        if self.reported_factor is not None and not self.reported_factor.strip():
            raise ValueError("reported factor label must be non-empty when supplied")


def native_risk_factor_label(shift: ResolvedShift, *, bucket: bool = True) -> str:
    return _label(shift, bucket=bucket)


def render_native_risk_factor_states(states: tuple[NativeRiskFactorState, ...]) -> str:
    if len({row.shift.key for row in states}) != len(states):
        raise ValueError("native factor configuration requires unique semantic axes")
    validate_native_risk_factor_labels(row.shift for row in states)
    return csv_report(("Key", "Factor", "BaseValue", "ShiftSize"), [
        (_label(row.shift, bucket=False), row.reported_factor or _label(row.shift),
         format_number(row.reported_base, 8), format_number(row.reported_shift, 8))
        for row in sorted(states, key=lambda row: _order(row.shift))])


class NativeParMatrix(Protocol):
    raw_keys: tuple[RiskFactorKey, ...]
    par_keys: tuple[RiskFactorKey, ...]
    values: tuple[tuple[float, ...], ...]


def render_native_risk_factor_configuration(
    result: RepricingResult, base_nodes: Mapping[RiskFactorKey, float],
    *, reported_shift_overrides: Mapping[RiskFactorKey, float] | None = None,
) -> str:
    overrides = dict(reported_shift_overrides or {})
    if (set(overrides) - {f.shift.key for f in result.factors}
            or any(not isfinite(v) or v < 0 for v in overrides.values())):
        raise ValueError("reported shift override does not match raw factor axes")
    return render_native_risk_factor_states(tuple(
        NativeRiskFactorState(factor.shift, base_nodes[factor.shift.key], factor.actual_shift,
                              base_nodes[factor.shift.key],
                              overrides.get(factor.shift.key, factor.actual_shift))
        for factor in result.factors))


def render_native_rate_fx_par_reports(
    jacobian: NativeParMatrix, base_par: Mapping[RiskFactorKey, float],
    shifts: tuple[ResolvedShift, ...], *, include_matrices: bool,
) -> dict[str, str]:
    validate_native_risk_factor_labels(shifts)
    by_key = {shift.key: shift for shift in shifts}
    if set(jacobian.par_keys) != set(base_par):
        raise ValueError("par report axes must exactly match published par rates")
    par_order = sorted(jacobian.par_keys, key=lambda k: _order(by_key[k]))
    raw_order = sorted(jacobian.raw_keys, key=lambda k: _order(by_key[k]))
    label = lambda key: _label(by_key[key], bucket=False)
    reports = {"scenario_par_rates": csv_report(("ParKey", "BaseParRate", "ScenarioParRate"), [
        (label(key), format_number(base_par[key], 12),
         format_number(base_par[key] + by_key[key].size, 12)) for key in par_order])}
    if include_matrices:
        raw_index = {key: i for i, key in enumerate(jacobian.raw_keys)}
        par_index = {key: i for i, key in enumerate(jacobian.par_keys)}
        matrix = np.asarray(jacobian.values)
        inverse = np.linalg.inv(matrix)
        rows, inverse_rows = [], []
        # Sparse representation omits entries that round to zero at the
        # published twelve-decimal precision. The full typed matrix is retained.
        for par in par_order:
            for raw in raw_order:
                i, j = raw_index[raw], par_index[par]
                value, inverse_value = float(matrix[i, j]), float(inverse[j, i])
                if abs(value) >= 0.5e-12:
                    rows.append((label(par), label(raw), format_number(value, 12)))
                if abs(inverse_value) >= 0.5e-12:
                    inverse_rows.append((label(raw), label(par), format_number(inverse_value, 12)))
        reports["jacobi"] = csv_report(("ParFactor", "RawFactor", "ParSensitivity"), rows)
        reports["jacobi_inverse"] = csv_report(("RawFactor(z)", "ParFactor(c)", "dz/dc"), inverse_rows)
    return reports
