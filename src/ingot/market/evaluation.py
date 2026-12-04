"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping, Sequence
import re
import xml.etree.ElementTree as ET
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.adapters.ore_input import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
from .build import build_market
from .contracts import compile_cashflow_specs
from .conventions import _date, _fx_adjusted_value_date
from .snapshot import load_market_snapshot


def evaluate_cashflows(
    request: RunRequest,
    specs: tuple[CashflowSpec, ...],
    built_market: BuiltMarket | None = None,
) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
    """Evaluate schedules using explicit selected curves, fixings and FX spots.

    A floating coupon uses an observed fixing when available. Missing past
    fixings fail closed; otherwise the simple forward is
    ``(DF(start) / DF(end) - 1) / index_accrual`` and the spread is added only
    after the index rate is determined. Payment discounting uses the currency
    discount curve and contractual pay date.
    """
    snapshot = None if built_market is not None else load_market_snapshot(request)
    market = built_market if built_market is not None else build_market(request, snapshot)
    if market.asof != request.context.asof:
        raise ValueError("built market asof does not match valuation context")
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    settings.evaluationDate = _date(request.context.asof)
    try:
        config = request.market_configuration
        discounts = (snapshot.currency_discount_curves if snapshot is not None else {
            key.split(":", 1)[1]: str(info["curve_id"])
            for key, info in market.provenance.items()
            if key.startswith("discount:") and "curve_id" in info
        })
        fx_spots_asof = market.fx_spots_asof
        specs_by_trade_leg: dict[tuple[str, int], list[CashflowSpec]] = {}
        for spec in specs:
            specs_by_trade_leg.setdefault((spec.trade_id, spec.leg_no), []).append(spec)
        flows: list[CompiledCashflow | EvaluatedFXForward] = []
        for trade in request.portfolio:
            if isinstance(trade, CapFloorTrade):
                continue
            if isinstance(trade, FXForward):
                value_date = _fx_adjusted_value_date(request, trade)
                maturity = _date(value_date)
                if value_date <= request.context.asof:
                    raise UnsupportedInputError(f"FX forward {trade.trade_id} must mature after the valuation date")
                def fx_to_base(ccy: str) -> float:
                    if ccy == request.context.base_currency:
                        return 1.0
                    pair = (request.context.base_currency, ccy)
                    reverse = (ccy, request.context.base_currency)
                    if pair in fx_spots_asof:
                        return 1.0 / fx_spots_asof[pair]
                    if reverse in fx_spots_asof:
                        return fx_spots_asof[reverse]
                    raise UnsupportedInputError(f"no explicit FX spot from {ccy} to base {request.context.base_currency}")
                factors: dict[str, float] = {}
                for ccy in (trade.bought_currency, trade.sold_currency):
                    curve_id = discounts.get(ccy)
                    if not curve_id or ccy not in market.discount_curves:
                        raise UnsupportedInputError(f"no supported discount curve for FX currency {ccy}")
                    factors[ccy] = market.discount_curves[ccy].discount(maturity)
                notional_currency = min(trade.bought_currency, trade.sold_currency)
                notional = trade.bought_amount if trade.bought_currency == notional_currency else trade.sold_amount
                flows.append(EvaluatedFXForward(
                    trade.trade_id, factors[trade.bought_currency], factors[trade.sold_currency],
                    fx_to_base(trade.bought_currency), fx_to_base(trade.sold_currency),
                    trade.sold_currency, notional_currency, notional, value_date,
                ))
                continue
            for leg_no, leg in enumerate(trade.legs):
                if leg.currency not in discounts:
                    raise ValueError(f"no discounting curve for {leg.currency} in market config {config}")
                disc_id = discounts[leg.currency]
                if leg.currency not in market.discount_curves:
                    raise ValueError(f"missing raw discount curve {disc_id}")
                discount_curve = market.discount_curves[leg.currency]
                forward_curve = None
                if leg.leg_type == "float":
                    if leg.index not in market.forwarding_curves:
                        raise ValueError(f"no supported forwarding curve configured for index {leg.index!r}")
                    forward_curve = market.forwarding_curves[leg.index]
                for spec in specs_by_trade_leg.get((trade.trade_id, leg_no), []):
                    coupon = spec.fixed_rate
                    fixing_value = None
                    if spec.index is not None:
                        fixing_date = spec.fixing_date
                        assert fixing_date is not None and forward_curve is not None
                        fixing_value = market.fixings.get((spec.index, fixing_date))
                        if fixing_date < request.context.asof and fixing_value is None:
                            raise UnsupportedInputError(f"missing historical fixing {spec.index} for {fixing_date.isoformat()}")
                        if fixing_value is None:
                            df_start = forward_curve.discount(_date(spec.accrual_start))
                            df_end = forward_curve.discount(_date(spec.accrual_end))
                            fixing_value = (df_start / df_end - 1.0) / spec.accrual
                        coupon = fixing_value + spec.spread
                    assert coupon is not None
                    discount_factor = discount_curve.discount(_date(spec.pay_date))
                    flows.append(CompiledCashflow(
                        spec.trade_id, spec.leg_no, spec.cashflow_no, spec.pay_date,
                        spec.accrual_start, spec.accrual_end, spec.accrual, spec.notional,
                        coupon, spec.payer, spec.currency, discount_factor,
                        spec.fixing_date, fixing_value,
                    ))
        return tuple(flows)
    finally:
        settings.evaluationDate = old_evaluation_date


def compile_cashflows(request: RunRequest) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
    """Compatibility facade: compile contractual schedules then evaluate markets."""
    return evaluate_cashflows(request, compile_cashflow_specs(request))
