"""Combined credit contribution and source-proven invariant scenario closure."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from ingot.adapters.risk_inputs.market_risk_combined_types import CombinedRiskAxis
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import RepricedFactor, RepricedScenario, RepricingResult
from ingot.sensitivity.types import UnsupportedSensitivityError


def complete_credit_cross_scenarios(
    result: RepricingResult, currency: str,
    axes: Mapping[RiskFactorKey, CombinedRiskAxis],
    configured_pairs: tuple[tuple[RiskFactorKey, RiskFactorKey], ...],
    *, compute_gamma: bool,
) -> tuple[RepricingResult, tuple[RiskFactorKey, ...]]:
    """Restore native scenario rows for source-proven nondependency axes.

    The selected single-name and constituent-basket CDS price consumes only
    its explicit coupon-currency discount curve, survival/recovery curves,
    and terms. It never consumes an index-forwarding curve or a foreign
    discount curve. A configured mixed scenario with one such invariant axis
    has precisely the already computed single-UP NPV; its cross gamma is
    identically zero. Do not infer invariance merely from zero observed P&L.
    """
    original = {factor.shift.key for factor in result.factors}
    existing_pairs = {frozenset(row.factors) for row in result.scenarios
                      if row.direction == "joint_up"}
    up = {row.factors[0]: row for row in result.scenarios if row.direction == "up" and len(row.factors) == 1}
    extra = {}
    scenarios = []
    for pair in configured_pairs:
        if frozenset(pair) in existing_pairs:
            continue
        live = [key for key in pair if key in original]
        missing = [key for key in pair if key not in original]
        if len(set(pair)) != 2 or any(key not in axes for key in pair):
            raise UnsupportedSensitivityError("invalid configured common credit cross axes")
        if any(absent.kind != "INDEX_CURVE" and not (
                absent.kind == "DISCOUNT_CURVE" and absent.qualifier != currency) for absent in missing):
            raise UnsupportedSensitivityError("omitted credit scenario axis has no source nondependency proof")
        # Pairs where neither axis is a product dependency cannot publish
        # a nonzero scenario; no synthetic all-zero report is needed.
        if not live:
            continue
        if len(live) != 1 or len(missing) != 1:
            raise UnsupportedSensitivityError("missing joint scenario on two priced CDS dependencies")
        absent, active = missing[0], live[0]
        if absent not in axes or active not in up:
            raise UnsupportedSensitivityError("invariant credit scenario lacks a verified factor or UP state")
        axis = axes[absent]
        if axis.shift.kind != "absolute":
            raise UnsupportedSensitivityError("invariant credit cross axis requires absolute source shift")
        extra[absent] = RepricedFactor(
            axis.shift, axis.actual_shift, axis.actual_shift, 0., 0. if compute_gamma else None)
        existing = up[active]
        scenarios.append(RepricedScenario(
            pair, "joint_up", existing.npv,
            stable_digest((existing.fingerprint, "source_credit_non_dependency",
                           absent.kind, absent.qualifier, absent.coordinate)),
            0, 1))
    return replace(result, factors=(*result.factors, *extra.values()),
                   scenarios=(*result.scenarios, *scenarios)), tuple(extra)
