"""Opt-in float64 first-order built-zero-node AAD for native fixed/IBOR NPV."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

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


__all__ = ["prepare_swap_npv", "evaluate_swap_npv", "differentiate_swap_npv",
           "ResolvedSwapNpv", "SwapNpvAadResult", "NumericalBackend"]
