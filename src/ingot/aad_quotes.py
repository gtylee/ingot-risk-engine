"""Opt-in hybrid market quote sensitivity using a reusable priced-node Jacobian."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from ingot.aad import SwapNpvAadResult, differentiate_swap_npv, prepare_swap_npv
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.risk_objective import RiskAxis, RiskObjective
from ingot.market.quote_jacobian import prepare_quote_jacobian
from ingot.market.quote_jacobian_contracts import CalibrationJacobian, METHOD
from ingot.market.quote_jacobian_source import market_identity
from ingot.numerical.resolved_swap import ResolvedSwapNpv

from ingot.numerical.implicit_calibration import IMPLICIT_METHOD, SOLVE_REL_TOL


@dataclass(frozen=True, slots=True)
class QuoteSensitivityResult:
    """First derivative of NPV under raw rate quote calibration (typed method)."""

    snapshot_identity: str
    plan_identity: str
    npv: float
    objective: RiskObjective
    quote_axis: RiskAxis
    values: tuple[float, ...]
    method: str = METHOD
    solve_residual: float | None = None

    def __post_init__(self) -> None:
        values = tuple(float(x) for x in self.values)
        methods = {METHOD: "hybrid", IMPLICIT_METHOD: "implicit"}
        if (not isinstance(self.objective,RiskObjective) or self.method not in methods
                or self.objective.derivative_method != methods[self.method]
                or self.objective.market_treatment != "rebuilt_market"
                or ((self.method == METHOD) != (self.solve_residual is None))
                or (self.solve_residual is not None and (not isfinite(self.solve_residual) or not 0 <= self.solve_residual <= SOLVE_REL_TOL))
                or not isinstance(self.quote_axis,RiskAxis) or len(values) != len(self.quote_axis.keys)
                or any(k.kind != "CURVE_QUOTE" for k in self.quote_axis.keys)
                or any(not isfinite(x) for x in (*values,self.npv))
                or any(not isinstance(s,str) or len(s)!=64 or any(c not in "0123456789abcdef" for c in s)
                       for s in (self.snapshot_identity,self.plan_identity))):
            raise ValueError("verified quote sensitivity identities and finite values required")
        object.__setattr__(self,"values",values)

    @property
    def delta_per_bp(self) -> tuple[float, ...]:
        return tuple(v*1e-4 for v in self.values)

    @property
    def units(self) -> tuple[str, ...]:
        return tuple(f"{self.objective.value_unit}/{d.unit}" for d in self.quote_axis.definitions)


def align_swap_node_gradient(snapshot, plan: ResolvedSwapNpv, result: SwapNpvAadResult) -> np.ndarray:
    """Align authenticated same-market physical-node AAD with a calibration source.

    The plan may select a subset of the market closure. Every selected node
    must have exactly the same dated source and semantic definition as the
    snapshot; unselected upstream nodes carry zero direct PV gradient. They remain available to a later quote-chain calculation.
    """
    if (not isinstance(plan,ResolvedSwapNpv)
            or not isinstance(result,SwapNpvAadResult) or result.plan_identity != plan.identity
            or result.trade_ids != plan.trade_ids or result.gradient.axis != plan.risk_axis):
        raise ValueError("quote sensitivity requires the exact completed swap node-AAD result")
    if plan.selection.asof != snapshot.source_market.asof:
        raise ValueError("valuation plan asof differs from calibration snapshot")
    sources = dict(snapshot.curve_sources)
    if any(sources.get(cid) != digest for cid,digest in plan.selection.curve_sources):
        raise ValueError("valuation plan curve sources differ from calibration snapshot")
    if (result.gradient.objective.name != "portfolio_npv"
            or result.gradient.objective.value_unit != "currency_amount"
            or result.gradient.objective.measure != plan.selection.measure
            or result.gradient.objective.value_currency != plan.selection.valuation_currency
            or result.gradient.objective.market_treatment != "frozen_market"):
        raise ValueError("node AAD objective differs from supported deterministic valuation")
    positions = {definition.key:(i,definition) for i,definition in enumerate(snapshot.node_axis.definitions)}
    g = np.zeros(len(snapshot.node_axis.keys),dtype=np.float64)
    for definition,value in zip(plan.risk_axis.definitions,result.gradient.values,strict=True):
        if definition.key not in positions or positions[definition.key][1] != definition:
            raise ValueError("physical node gradient axis differs from calibration snapshot")
        g[positions[definition.key][0]] = value
    return g


def project_swap_quote_risk(snapshot: CalibrationJacobian, plan: ResolvedSwapNpv,
                            result: SwapNpvAadResult) -> QuoteSensitivityResult:
    """Project authenticated physical node gradient via the hybrid J-transpose g."""
    if not isinstance(snapshot, CalibrationJacobian):
        raise TypeError("typed hybrid calibration Jacobian required")
    g = align_swap_node_gradient(snapshot, plan, result)
    values = np.asarray(snapshot.jacobian,dtype=np.float64).T @ g
    objective = RiskObjective("portfolio_npv","currency_amount",plan.selection.measure,
                              "rebuilt_market","hybrid",plan.selection.valuation_currency)
    return QuoteSensitivityResult(snapshot.identity,plan.identity,sum(result.npvs),objective,
                                  snapshot.quote_axis,tuple(float(x) for x in values))


def differentiate_swap_market_quotes(request: AnalyticsRequest, snapshot: CalibrationJacobian,
                                     *, device: str = "cpu") -> QuoteSensitivityResult:
    """Freeze the exact selected source quote market, then price and map one plan."""
    if (not isinstance(request,AnalyticsRequest) or not isinstance(snapshot,CalibrationJacobian)
            or market_identity(request.market) != snapshot.source_identity):
        raise ValueError("raw request market differs from calibration Jacobian snapshot")
    plan = prepare_swap_npv(replace(request,market=snapshot.dated_market))
    return project_swap_quote_risk(snapshot,plan,differentiate_swap_npv(plan,device=device))


__all__ = ["CalibrationJacobian", "QuoteSensitivityResult", "prepare_quote_jacobian",
           "project_swap_quote_risk", "differentiate_swap_market_quotes"]
