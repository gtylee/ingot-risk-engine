"""Bounded Ibor-Ibor basis projection bootstrap with explicit leg mapping."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping, Any

import QuantLib as ql

from ingot.market_builders.ibor import SUPPORTED, _discount, _named_index
from ingot.market_builders.futures import _qdate, _pdate
from ingot.market_graph import CacheInputError


@dataclass(frozen=True, slots=True)
class BasisQuote:
    quote_id: str
    tenor: str
    spread: float  # Decimal rate on the explicitly selected base leg.


def build_ibor_basis_snapshot(asof: date, quotes: tuple[BasisQuote, ...], *,
                              base_index_name: str, other_index_name: str,
                              bootstrap_base_curve: bool,
                              known_projection_snapshot: Mapping[str, Any],
                              discount_snapshot: Mapping[str, Any],
                              settlement_days: int, calendar: str,
                              convention: str, end_of_month: bool,
                              base_payment_frequency: str,
                              other_payment_frequency: str,
                              basis_on_base_leg: bool,
                              payment_lag: int = 0,
                              subperiod_coupon_type: str | None = None) -> dict:
    """Bootstrap standard backward-generated Ibor basis swaps.

    Quote convention is the QuantLib base-leg spread. Nonstandard ORE
    subperiod, alternate frequency, and spread-placement variants fail closed.
    """
    if (type(asof) is not date or base_index_name not in SUPPORTED
            or other_index_name not in SUPPORTED or base_index_name == other_index_name
            or SUPPORTED[base_index_name].currency != SUPPORTED[other_index_name].currency
            or type(bootstrap_base_curve) is not bool or not quotes):
        raise CacheInputError("unsupported basis index mapping")
    if (subperiod_coupon_type is not None or payment_lag != 0
            or type(settlement_days) is not int or settlement_days < 0
            or calendar != SUPPORTED[base_index_name].calendar
            or convention != "ModifiedFollowing" or type(end_of_month) is not bool
            or base_payment_frequency != f"{SUPPORTED[base_index_name].tenor_months}M"
            or other_payment_frequency != f"{SUPPORTED[other_index_name].tenor_months}M"
            or basis_on_base_leg is not True):
        raise CacheInputError("unsupported basis schedule or ORE subperiod variant")
    target_name = base_index_name if bootstrap_base_curve else other_index_name
    known_name = other_index_name if bootstrap_base_curve else base_index_name
    if (known_projection_snapshot.get("index_name") != known_name
            or known_projection_snapshot.get("asof") != asof):
        raise CacheInputError("explicit known projection curve does not match chosen basis leg")
    old = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _qdate(asof)
    try:
        known = _discount({k: v for k, v in known_projection_snapshot.items() if k != "index_name"},
                          asof, SUPPORTED[known_name], True, ql)
        discount = _discount(discount_snapshot, asof, SUPPORTED[target_name], True, ql)
        target = ql.RelinkableYieldTermStructureHandle()
        known_handle = ql.YieldTermStructureHandle(known)
        base = _named_index(SUPPORTED[base_index_name], target if bootstrap_base_curve else known_handle, ql)
        other = _named_index(SUPPORTED[other_index_name], known_handle if bootstrap_base_curve else target, ql)
        cal = {"TARGET": ql.TARGET(), "UnitedKingdom": ql.UnitedKingdom(ql.UnitedKingdom.Exchange),
               "UnitedStates": ql.UnitedStates(ql.UnitedStates.Settlement)}[calendar]
        helpers, seen_ids, seen_pillars = [], set(), set()
        for quote in quotes:
            if (not isinstance(quote, BasisQuote) or not quote.quote_id or quote.quote_id in seen_ids
                    or not isfinite(quote.spread)):
                raise CacheInputError("invalid or duplicate basis quote")
            try:
                tenor = ql.Period(quote.tenor)
            except Exception as exc:
                raise CacheInputError("unsupported basis tenor") from exc
            if tenor.units() != ql.Years or tenor.length() <= 0:
                raise CacheInputError("basis tenor must be whole years")
            helper = ql.IborIborBasisSwapRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(quote.spread)), tenor, settlement_days,
                cal, ql.ModifiedFollowing, end_of_month, base, other,
                ql.YieldTermStructureHandle(discount), bootstrap_base_curve,
                True, ql.DateGeneration.Backward, payment_lag)
            pillar = _pdate(helper.pillarDate())
            if pillar in seen_pillars:
                raise CacheInputError("duplicate basis pillar")
            seen_ids.add(quote.quote_id)
            seen_pillars.add(pillar)
            helpers.append((quote, helper))
        curve = ql.PiecewiseLogLinearDiscount(_qdate(asof), [h for _, h in helpers],
                                               base.dayCounter() if bootstrap_base_curve else other.dayCounter())
        curve.discount(curve.maxDate())
        target.linkTo(curve)
        diagnostics = []
        for quote, helper in helpers:
            swap = helper.swap()
            swap.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(discount)))
            # Reprice the actual two floating coupon legs under their named
            # index projections and the separate discount curve.
            # The helper's diagnostic swap has zero spread. Apply the market
            # base-leg spread to its independently priced leg annuity.
            npv = swap.NPV() + swap.legBPS(0) * quote.spread / 1e-4
            if abs(npv / (abs(swap.legBPS(0)) / 1e-4)) > 1e-10:
                raise CacheInputError("basis contractual spread residual exceeds 1e-10")
            diagnostics.append((quote.quote_id, _pdate(helper.pillarDate()),
                                npv / (abs(swap.legBPS(0)) / 1e-4)))
        return {"asof": asof, "currency": SUPPORTED[target_name].currency,
                "index_name": target_name, "day_counter": "A365F" if target_name.startswith("GBP") else "A360",
                "knots": tuple((_pdate(d), float(curve.discount(d))) for d in curve.dates()),
                "diagnostics": tuple(diagnostics), "basis_leg": "base",
                "known_index_name": known_name, "discount_currency": SUPPORTED[target_name].currency}
    finally:
        ql.Settings.instance().evaluationDate = old


__all__ = ["BasisQuote", "build_ibor_basis_snapshot"]
