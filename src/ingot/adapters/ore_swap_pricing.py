"""Ordinary raw-input pricing for the supported configured EUR swap slice."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.ore_swap_request import ConfiguredEurSwapRequest, read_configured_eur_swap_request
from ingot.adapters.ore_swap_portfolio import (
    dated_inputs_from_market_closure, parse_global_fixings,
)
from ingot.cashflows.ore_swap import DatedSwapCouponValue, evaluate_ore_swap_leg
from ingot.cashflows.schedules import compile_schedule
from ingot.adapters.ore_eur_swap_curves import build_eur_swap_curve_closure
from ingot.conventions.calendar_adjustments import applied_calendar_adjustments


@dataclass(frozen=True, slots=True)
class ConfiguredEurSwapPricingResult:
    request: ConfiguredEurSwapRequest
    coupons: tuple[DatedSwapCouponValue, ...]
    npvs: tuple[tuple[str, float], ...]
    source_digest: str
    graph_digest: str
    source_hashes: tuple[tuple[str, str], ...]

    @property
    def trades(self) -> tuple[str, ...]:
        return tuple(name for name, _, _ in self.request.counterparties)

    def validate_sources_current(self) -> None:
        """Reject raw input changes between pricing and report publication.

        The pricing request binds paths and selected market roles. The result
        owns the hashes captured for the actual valuation, so source
        revalidation belongs here rather than on the request value.
        """
        if _source_hashes(self.request) != self.source_hashes:
            raise ValueError("raw ORE swap inputs changed before report publication")


def _source_hashes(request: ConfiguredEurSwapRequest) -> tuple[tuple[str, str], ...]:
    hashes = []
    for role, path in request.source_files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"raw ORE swap source is not a regular file: {path.name}")
        hashes.append((role, sha256(path.read_bytes()).hexdigest()))
    return tuple(hashes)


def _source_digest(graph_digest: str, hashes: tuple[tuple[str, str], ...]) -> str:
    return sha256(json.dumps(
        {"kind": "ingot-configured-eur-swap-input-v1", "graph_digest": graph_digest,
         "source_hashes": hashes}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def price_configured_eur_swaps(ore_xml: Path, *, paths: OreRunPaths | None = None) -> ConfiguredEurSwapPricingResult:
    request = read_configured_eur_swap_request(ore_xml, paths=paths)
    hashes = _source_hashes(request)
    index_names = tuple(sorted({leg.terms.index_name for leg in request.legs
                                if leg.terms.index_name is not None}))
    closure = build_eur_swap_curve_closure(
        request.market_sources, request.asof, request.pricing_role,
        required_indices=index_names)
    if closure.asof != request.asof:
        raise ValueError("configured EUR curve asof differs from the ORE request")
    discount, projections = dated_inputs_from_market_closure(closure)
    fixings = parse_global_fixings(request.fixing_file.read_text())
    with applied_calendar_adjustments(request.calendar_adjustments):
        coupons = tuple(row for leg in request.legs for row in evaluate_ore_swap_leg(
            leg, asof=request.asof, global_fixings=fixings, discount_curve=discount,
            projection_curves=projections, today_fixing="projected",
            use_at_par_coupons_curves=request.use_at_par_coupons_curves,
            use_at_par_coupons_trades=request.use_at_par_coupons_trades,
            calendar_adjustments=request.calendar_adjustments))
        expected_coupon_count = sum(len(compile_schedule(
            replace(leg.terms, index_name=None, fixed_rate=0.0)
            if leg.terms.index_name == "EUR-EONIA" else leg.terms))
            for leg in request.legs)
    if (len(coupons) != expected_coupon_count
            or any(row.settled != (row.payment_date <= request.asof) for row in coupons)):
        raise ValueError("ORE swap coupon schedule or settled-payment selection differs")
    npvs = tuple((trade_id, sum(row.signed_npv for row in coupons
                                if row.trade_id == trade_id))
                 for trade_id, _, _ in request.counterparties)
    if hashes != _source_hashes(request):
        raise ValueError("raw ORE swap inputs changed during pricing")
    role_hashes = dict(hashes)
    if any(role_hashes[name] != digest for name, digest in closure.source_hashes):
        raise ValueError("EUR curve source hashes differ from request source identity")
    source_digest = _source_digest(closure.graph_digest, hashes)
    return ConfiguredEurSwapPricingResult(request, coupons, npvs, source_digest,
                                          closure.graph_digest, hashes)
