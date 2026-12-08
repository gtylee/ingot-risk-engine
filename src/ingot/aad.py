"""Opt-in float64 first-order deterministic native NPV AAD."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ingot.cashflows.resolved_capfloor_npv import prepare_capfloor_npv
from ingot.market.optionlet_vol_quote import FlatOptionletVolQuote
from ingot.numerical.resolved_capfloor import ResolvedCapFloorNpv, evaluate_capfloor_npv
from ingot.cashflows.resolved_linear_npv import prepare_fra_npv, prepare_fx_forward_npv
from ingot.domain.fra import AdvanceFraContract
from ingot.market.fx_spot import FxSpotQuote
from ingot.numerical.resolved_fra import ResolvedFraNpv, evaluate_fra_npv
from ingot.numerical.resolved_fx_forward import ResolvedFxForwardNpv, evaluate_fx_forward_npv
from ingot.cashflows.resolved_swap_npv import prepare_swap_npv
from ingot.domain.risk_objective import RiskObjective
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.differentiate import differentiate_scalar
from ingot.numerical.resolved_swap import ResolvedSwapNpv, evaluate_swap_npv
from ingot.numerical.tensor_contracts import GradientResult


@dataclass(frozen=True, slots=True)
class SwapNpvAadResult:
    """Completed values and portfolio first derivatives, with explicit units."""

    plan_identity: str
    trade_ids: tuple[str, ...]
    npvs: tuple[float, ...]
    gradient: GradientResult

    def __post_init__(self) -> None:
        trades, npvs = tuple(self.trade_ids), tuple(float(pv) for pv in self.npvs)
        if (not isinstance(self.gradient, GradientResult)
                or not isinstance(self.plan_identity, str) or len(self.plan_identity) != 64
                or any(c not in "0123456789abcdef" for c in self.plan_identity)
                or not trades or any(not isinstance(t, str) or not t.strip() for t in trades)
                or len(trades) != len(npvs) or len(set(trades)) != len(trades)
                or any(not isfinite(pv) for pv in npvs)):
            raise ValueError("completed AAD result must carry valid plan, trades and gradients")
        object.__setattr__(self, "trade_ids", trades)
        object.__setattr__(self, "npvs", npvs)

    @property
    def delta_per_bp(self) -> tuple[float, ...]:
        """Currency amount for a one-bp built zero-node rate change (linear)."""
        return tuple(value * 1e-4 for value in self.gradient.values)


def differentiate_swap_npv(plan: ResolvedSwapNpv, *, device: str = "cpu") -> SwapNpvAadResult:
    """Differentiate the portfolio NPV against its unique physical node leaves."""
    backend = NumericalBackend.torch(device)
    leaves = tuple(backend.array(rate, requires_grad=True) for rate in plan.zero_rates)
    values = evaluate_swap_npv(plan, backend=backend, zero_rates=backend.stack(leaves))
    objective = RiskObjective(
        "portfolio_npv", "currency_amount", plan.selection.measure, "frozen_market",
        "pathwise", plan.selection.valuation_currency,
    )
    gradient = differentiate_scalar(backend.sum(values), leaves, objective=objective,
                                    axis=plan.risk_axis, backend=backend)
    return SwapNpvAadResult(plan.identity, plan.trade_ids, backend.materialize(values), gradient)


@dataclass(frozen=True, slots=True)
class ProductNpvAadResult:
    """One product PV and derivatives in the explicitly declared physical units."""

    plan_identity: str
    trade_id: str
    npv: float
    gradient: GradientResult

    def __post_init__(self) -> None:
        if (not isinstance(self.gradient, GradientResult) or not isfinite(self.npv)
                or not isinstance(self.trade_id, str) or not self.trade_id.strip()
                or not isinstance(self.plan_identity, str) or len(self.plan_identity) != 64
                or any(c not in "0123456789abcdef" for c in self.plan_identity)):
            raise ValueError("completed product AAD requires finite PV, plan and gradient")

    @property
    def rate_delta_per_bp(self):
        return tuple((factor.key, value * 1e-4)
                     for factor, value in zip(self.gradient.axis.definitions, self.gradient.values, strict=True)
                     if factor.key.kind == "ZERO_RATE")

    @property
    def volatility_delta_per_unit(self):
        """First derivative per one absolute quoted volatility unit, not vol bp."""
        return tuple((factor.key, value)
                     for factor, value in zip(self.gradient.axis.definitions, self.gradient.values, strict=True)
                     if factor.key.kind == "OPTIONLET_VOLATILITY")

    @property
    def spot_delta_per_unit(self):
        return tuple((factor.key, value)
                     for factor, value in zip(self.gradient.axis.definitions, self.gradient.values, strict=True)
                     if factor.key.kind == "FX_SPOT")


def _differentiate_product(plan, evaluate, trade_id, objective_name, device):
    backend = NumericalBackend.torch(device)
    leaves = tuple(backend.array(value, requires_grad=True) for value in plan.factor_values)
    value = evaluate(plan, backend=backend, factor_values=backend.stack(leaves))
    objective = RiskObjective(objective_name, "currency_amount", plan.selection.measure,
                              "frozen_market", "pathwise", plan.selection.valuation_currency)
    gradient = differentiate_scalar(value, leaves, objective=objective,
                                    axis=plan.risk_axis, backend=backend)
    return ProductNpvAadResult(plan.identity, trade_id, backend.materialize(value)[0], gradient)


def differentiate_fra_npv(plan: ResolvedFraNpv, *, device: str = "cpu") -> ProductNpvAadResult:
    return _differentiate_product(plan, evaluate_fra_npv, plan.contract.trade_id, "fra_npv", device)


def differentiate_fx_forward_npv(plan: ResolvedFxForwardNpv, *, device: str = "cpu") -> ProductNpvAadResult:
    return _differentiate_product(plan, evaluate_fx_forward_npv, plan.trade.trade_id, "fx_forward_npv", device)


def differentiate_capfloor_npv(plan: ResolvedCapFloorNpv, *, device: str = "cpu") -> ProductNpvAadResult:
    return _differentiate_product(plan, evaluate_capfloor_npv, plan.trade.trade_id, "capfloor_npv", device)


__all__ = ["prepare_swap_npv", "evaluate_swap_npv", "differentiate_swap_npv",
           "ResolvedSwapNpv", "SwapNpvAadResult", "NumericalBackend",
           "AdvanceFraContract", "FxSpotQuote", "ResolvedFraNpv", "ResolvedFxForwardNpv",
           "ProductNpvAadResult", "prepare_fra_npv", "evaluate_fra_npv", "differentiate_fra_npv",
           "prepare_fx_forward_npv", "evaluate_fx_forward_npv", "differentiate_fx_forward_npv",
           "FlatOptionletVolQuote", "ResolvedCapFloorNpv", "prepare_capfloor_npv",
           "evaluate_capfloor_npv", "differentiate_capfloor_npv"]
