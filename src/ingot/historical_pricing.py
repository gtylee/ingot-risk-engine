"""Ordinary raw-input pricing of the bounded historical EUR swap contract."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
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
    graph_digest: str
    source_hashes: tuple[tuple[str, str], ...]

    @property
    def trades(self) -> tuple[str, ...]:
        return tuple(name for name, _, _ in self.request.counterparties)


def _source_hashes(request: HistoricalSwapRequest) -> tuple[tuple[str, str], ...]:
    return tuple((role, sha256(path.read_bytes()).hexdigest())
                 for role, path in request.source_files)


def _source_digest(graph_digest: str, hashes: tuple[tuple[str, str], ...]) -> str:
    return sha256(json.dumps(
        {"kind": "ingot-historical-eur-swap-input-v1", "graph_digest": graph_digest,
         "source_hashes": hashes}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def price_historical_swaps(ore_xml: Path) -> HistoricalSwapPricingResult:
    request = read_historical_swap_request(ore_xml)
    hashes = _source_hashes(request)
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
    if hashes != _source_hashes(request):
        raise ValueError("raw historical swap inputs changed during pricing")
    role_hashes = dict(hashes)
    mapping = {"curveconfig.xml": "curveConfigFile", "conventions.xml": "conventionsFile",
               "market_20160205.txt": "marketDataFile", "todaysmarket.xml": "marketConfigFile"}
    if any(role_hashes[mapping[name]] != digest for name, digest in closure.source_hashes):
        raise ValueError("EUR closure raw inputs differ from request source identity")
    source_digest = _source_digest(closure.graph_digest, hashes)
    return HistoricalSwapPricingResult(request, coupons, npvs, source_digest,
                                       closure.graph_digest, hashes)
