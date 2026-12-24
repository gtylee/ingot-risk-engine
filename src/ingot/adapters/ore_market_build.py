"""Source-bound ORE market orchestration around typed market kernels."""
from __future__ import annotations

from ingot.errors import UnsupportedInputError
from ingot.domain import CompiledCashflow, EvaluatedFXForward, RunRequest
from ingot.market.build import build_market_from_snapshot
from ingot.market.contracts import compile_cashflow_specs
from ingot.market.evaluation import (CONTRACTUAL_PERIOD_FORWARD,
                                     evaluate_cashflows)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.sensitivity.coupon_mode import coupon_mode
from .ore_market_snapshot import load_market_snapshot


def build_source_bound_market(request: RunRequest, snapshot: MarketSnapshot, *,
                              allow_inverse_fx_spots: bool = False) -> BuiltMarket:
    """Validate that a typed market snapshot still matches the raw ORE inputs."""
    current = load_market_snapshot(request, allow_inverse_fx_spots=allow_inverse_fx_spots)
    if snapshot != current:
        raise UnsupportedInputError(
            "market snapshot differs from the currently selected role, configuration, or raw quotes")
    with coupon_mode(request.use_at_par_coupons_curves):
        return build_market_from_snapshot(request, snapshot)


def compile_source_cashflows(
    request: RunRequest, *, projection_mode: str = CONTRACTUAL_PERIOD_FORWARD,
) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
    """Load source inputs, build their market, then evaluate contractual cashflows."""
    snapshot = load_market_snapshot(request)
    market = build_source_bound_market(request, snapshot)
    return evaluate_cashflows(request, compile_cashflow_specs(
                                  request, index_overrides=snapshot.index_overrides), market,
                              projection_mode=projection_mode)
