"""Ordinary raw-input pricing of the bounded historical EUR swap contract."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ingot.adapters.ore_historical_request import HistoricalSwapRequest, read_historical_swap_request
from ingot.adapters.ore_example51 import parse_global_fixings
from ingot.cashflows.example51 import (Example51CouponValue, dated_inputs_from_closure,
                                       evaluate_example51_leg)
from ingot.market.example51 import build_example51_eur_closure


@dataclass(frozen=True, slots=True)
class HistoricalSwapPricingResult:
    request: HistoricalSwapRequest
    coupons: tuple[Example51CouponValue, ...]
    npvs: tuple[tuple[str, float], ...]
    source_digest: str

    @property
    def trades(self) -> tuple[str, ...]:
        return tuple(name for name, _, _ in self.request.counterparties)


def price_historical_swaps(ore_xml: Path) -> HistoricalSwapPricingResult:
    request = read_historical_swap_request(ore_xml)
    closure = build_example51_eur_closure(request.market_source_dir)
    if closure.asof != request.asof:
        raise ValueError("historical EUR curve asof differs from the request")
    discount, forward = dated_inputs_from_closure(closure)
    fixings = parse_global_fixings(request.fixing_file.read_text())
    coupons = tuple(row for leg in request.legs for row in evaluate_example51_leg(
        leg, asof=request.asof, global_fixings=fixings, discount_curve=discount,
        euribor_6m_curve=forward, today_fixing="projected"))
    if len(coupons) != 320 or sum(not row.settled for row in coupons) != 308:
        raise ValueError("historical swap coupon count or settled-flow selection differs")
    npvs = tuple((trade_id, sum(row.signed_npv for row in coupons
                                if row.trade_id == trade_id))
                 for trade_id, _, _ in request.counterparties)
    return HistoricalSwapPricingResult(request, coupons, npvs, closure.graph_digest)
