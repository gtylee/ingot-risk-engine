"""Translate a bounded resolved ORE swap market into the native request."""

from __future__ import annotations

from hashlib import sha256

import QuantLib as ql

from ingot.domain.analytics_request import AnalyticsRequest, AnalyticsSelection, Portfolio, ValuationSettings
from ingot.domain.requests import RunRequest
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_inputs import DatedCurve, MarketConfiguration, MarketInputs
from ingot.conventions.registry import IndexConventionRegistry
from ingot.market_types import BuiltMarket, MarketSnapshot


def native_swap_request_from_ore(
    request: RunRequest, snapshot: MarketSnapshot, built: BuiltMarket, *, cashflows: bool = True,
) -> AnalyticsRequest:
    """Translate only resolved, source-bound, log-linear ordinary swap markets.

    This adapter does not read XML, recalibrate, price or write reports. It
    is the typed convergence boundary; unsupported ORE analytics continue
    on their existing routes until their native equivalent is demonstrated.
    """
    if not all(isinstance(value, cls) for value, cls in (
        (request, RunRequest), (snapshot, MarketSnapshot), (built, BuiltMarket)
    )):
        raise TypeError("resolved typed ORE request, snapshot and built market required")
    asof, currency = request.context.asof, request.context.base_currency
    if (snapshot.asof != asof or built.asof != asof or snapshot.base_currency != currency
            or built.base_currency != currency):
        raise ValueError("ORE source market differs from valuation date or currency")
    if (not request.portfolio or any(not isinstance(trade, Swap) for trade in request.portfolio)
            or any(leg.currency != currency for trade in request.portfolio for leg in trade.legs)):
        raise UnsupportedAnalyticsError("native ordinary adapter requires single-currency swaps")
    indices = {leg.index for trade in request.portfolio for leg in trade.legs
               if leg.leg_type == "float"}
    conventions = IndexConventionRegistry(snapshot.index_overrides)
    if conventions != IndexConventionRegistry(built.index_overrides):
        raise ValueError("ORE built and selected index conventions differ")
    for name in indices:
        if conventions.resolve(name).overnight and conventions.override(name) is not None:
            raise UnsupportedAnalyticsError("ordinary ORE adapter does not yet support custom overnight traded coupons")
    selector = snapshot.selected_market_role
    if (selector is None or selector.role != "pricing"
            or selector.requested_configuration != request.market_configuration):
        raise ValueError("ORE source must bind the requested pricing market role")

    curves = {}
    # Use selected exact IDs, not currency/index naming conventions.
    discounts = {currency: snapshot.currency_discount_curves[currency]}
    projections = {index: snapshot.index_forward_curves[index] for index in sorted(indices)}
    rows = [("discount", code, ref, built.discount_curves[code])
            for code, ref in discounts.items()]
    rows += [("forward", index, ref, built.forwarding_curves[index])
             for index, ref in projections.items()]
    for role, key, ref, curve in rows:
        provenance = built.provenance.get(f"{role}:{key}", {})
        expected_reference = selector.objects[
            "DiscountingCurves" if role == "discount" else "IndexForwardingCurves"
        ].values[key]
        if (provenance.get("curve_id") != ref
                or provenance.get("object_reference") != expected_reference
                or provenance.get("selected_configuration") != selector.selected_configuration
                or provenance.get("market_role") != selector.role
                or provenance.get("source_sha256") != snapshot.source_sha256
                or provenance.get("curve_currency") != currency):
            raise ValueError(f"ORE built curve {ref!r} differs from the selected role/source")
        if type(curve) is not ql.DiscountCurve or curve.referenceDate().to_date() != asof:
            raise UnsupportedAnalyticsError(
                "native ordinary adapter requires exact log-linear discount nodes and reference date")
        nodes = tuple((day.to_date(), float(value)) for day, value in curve.nodes())
        source_identity = sha256(repr((ref, expected_reference,
            tuple(sorted(snapshot.source_sha256.items())), provenance.get("quote_ids"),
            provenance.get("recipe"))).encode()).hexdigest()
        converted = DatedCurve(ref, currency, nodes, curve.dayCounter().name(),
                               extrapolate=bool(curve.allowsExtrapolation()),
                               provenance=f"ore-selected:{source_identity}")
        if ref in curves and converted != curves[ref]:
            raise ValueError("selected ORE roles share a curve ID with different curve data")
        curves[ref] = converted

    if not request.imply_todays_fixings:
        for key in built.fixings:
            if key[0] in indices and key[1] == asof and key not in snapshot.fixings:
                raise UnsupportedAnalyticsError("native ordinary adapter requires sourced asof fixings")
    # The source selection has already decided whether an as-of row is
    # admitted by implyTodaysFixings and fixingCutoff. Do not discard an
    # explicitly cutoff-admitted as-of observation here; the separate
    # today_fixing setting still controls fallback projection when no row is
    # selected.
    fixings = {key: value for key, value in built.fixings.items()
               if key[0] in indices and key[1] <= asof}
    source = sha256(repr(tuple(sorted(snapshot.source_sha256.items()))).encode()).hexdigest()
    return AnalyticsRequest(
        request.context, Portfolio(request.portfolio),
        MarketInputs(asof, tuple(curves.values()), fixings, f"ore-selected:{source}",
                     index_conventions=conventions,
                     index_convention_identity=conventions.binding_identity),
        MarketConfiguration(selector.selected_configuration, discounts, projections),
        ValuationSettings(
            today_fixing="projected" if request.imply_todays_fixings else "historical",
            use_at_par_coupons_curves=request.use_at_par_coupons_curves,
            use_at_par_coupons_trades=request.use_at_par_coupons_trades),
        analytics=AnalyticsSelection(cashflows=cashflows),
    )
