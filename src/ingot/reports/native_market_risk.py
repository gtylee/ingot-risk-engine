"""Source-agnostic native sensitivity, scenario, and par conversion reports."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

import numpy as np

from ingot.reports.schema import currency, csv_report, format_number, name
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_conversion import ParJacobian
from ingot.sensitivity.repricing import RepricingResult
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class NativeRateFxTradeRisk:
    trade_id: str
    trade_currency: str
    base_to_trade: float
    result: RepricingResult
    par_deltas: Mapping[RiskFactorKey, float]

    def __post_init__(self):
        name(self.trade_id, "risk trade ID")
        currency(self.trade_currency)
        if not isfinite(self.base_to_trade) or self.base_to_trade <= 0:
            raise ValueError("trade currency conversion must be positive and finite")
        if set(self.par_deltas) != {f.shift.key for f in self.result.factors}:
            raise ValueError("par P&L must contain exactly the raw risk axes")


def _label(shift: ResolvedShift, *, bucket: bool = True) -> str:
    value = f"{shift.label.ore_type}/{shift.label.name}/{shift.label.index}"
    if bucket:
        coord = ("spot" if shift.key.kind == "FX_SPOT" else
                 shift.key.coordinate_value("pillar") or shift.key.coordinate_value("tenor"))
        if coord is None:
            raise ValueError("risk factor requires a configured bucket")
        value += f"/{coord}"
    return value


def _native_number(value: float | None, precision: int) -> str:
    """Native reports suppress signed zero at the displayed precision."""
    result = format_number(value, precision)
    if value is not None and result.startswith("-") and float(result) == 0:
        return result[1:]
    return result


def _order(shift: ResolvedShift):
    ranks = {"DiscountCurve": 0, "IndexCurve": 1, "FXSpot": 2}
    return (ranks[shift.label.ore_type], shift.label.name, shift.label.index)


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

        for factor in sorted(result.factors, key=lambda f: _order(f.shift)):
            append(_label(factor.shift), factor.target_shift, "", 0.,
                   trade.par_deltas[factor.shift.key] if par else factor.delta_pnl,
                   None if par else factor.gamma_pnl)
        if not par:
            pairs = []
            for cross in result.crosses:
                first, second = sorted((by_key[key] for key in cross.factors),
                                       key=lambda f: _order(f.shift))
                pairs.append((first, second, cross.cross_gamma_pnl))
            for first, second, gamma in sorted(pairs, key=lambda p: (_order(p[0].shift), _order(p[1].shift))):
                append(_label(first.shift), first.target_shift, _label(second.shift),
                       second.target_shift, 0., gamma)
    return csv_report(_SENSITIVITY_COLUMNS, rows)


def render_native_rate_fx_scenarios(
    trades: tuple[NativeRateFxTradeRisk, ...], threshold: float,
) -> str:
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
                                   key=lambda f: _order(f.shift)))
            selected.append((scenario, factors, difference))
        for scenario, factors, difference in sorted(selected, key=lambda row: (
                1 if len(row[1]) == 2 else 0,
                _order(row[1][0].shift)[0], tuple(directions).index(row[0].direction),
                tuple(_order(f.shift) for f in row[1]))):
            rows.append((trade.trade_id, ":".join(_label(f.shift) for f in factors),
                         directions[scenario.direction], _native_number(result.base_npv, 2),
                         _native_number(factors[0].actual_shift, 6),
                         _native_number(factors[1].actual_shift if len(factors) > 1 else None, 6),
                         _native_number(scenario.npv, 2), _native_number(difference, 2)))
    return csv_report(_SCENARIO_COLUMNS, rows)


def render_native_risk_factor_configuration(
    result: RepricingResult, base_nodes: Mapping[RiskFactorKey, float],
) -> str:
    return csv_report(("Key", "Factor", "BaseValue", "ShiftSize"), [
        (_label(factor.shift, bucket=False), _label(factor.shift),
         format_number(base_nodes[factor.shift.key], 8), format_number(factor.actual_shift, 8))
        for factor in sorted(result.factors, key=lambda f: _order(f.shift))])


def render_native_rate_fx_par_reports(
    jacobian: ParJacobian, base_par: Mapping[RiskFactorKey, float],
    shifts: tuple[ResolvedShift, ...], *, include_matrices: bool,
) -> dict[str, str]:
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
