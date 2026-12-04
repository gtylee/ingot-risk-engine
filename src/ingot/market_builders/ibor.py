"""Historical EUR/GBP/USD dual-curve deposit, FRA, and swap bootstrap."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
import re
from typing import Any, Mapping

from ingot.market_builders.diagnostics import helper_residuals
from ingot.market_graph import BuildContext, CacheInputError, stable_digest
from ingot.risk_factors import QuoteKey, RiskFactorKey, RiskFactorRegistry


@dataclass(frozen=True, slots=True)
class IborConvention:
    currency: str
    index_name: str
    tenor_months: int
    fixing_days: int
    calendar: str
    fixed_frequency: str
    fixed_day_count: str


SUPPORTED = {
    "EUR-EURIBOR-6M": IborConvention("EUR", "EUR-EURIBOR-6M", 6, 2, "TARGET", "Annual", "30/360"),
    "EUR-EURIBOR-3M": IborConvention("EUR", "EUR-EURIBOR-3M", 3, 2, "TARGET", "Annual", "30/360"),
    "GBP-LIBOR-3M": IborConvention("GBP", "GBP-LIBOR-3M", 3, 0, "UnitedKingdom", "Annual", "A365"),
    "USD-LIBOR-3M": IborConvention("USD", "USD-LIBOR-3M", 3, 2, "UnitedStates", "Semiannual", "30/360"),
}


@dataclass(frozen=True, slots=True)
class IborQuote:
    quote_id: str
    kind: str
    tenor: str
    rate: float | None
    factor: RiskFactorKey
    optional: bool = False


def _ql_date(value: date, ql: Any) -> Any:
    return ql.Date(value.day, value.month, value.year)


def _py_date(value: Any) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _discount(snapshot: Mapping[str, Any], asof: date, convention: IborConvention, ql: Any) -> Any:
    if (snapshot.get("asof") != asof or snapshot.get("currency") != convention.currency
            or "index_name" in snapshot):
        raise CacheInputError("discount snapshot asof/currency differs from projection convention")
    name = snapshot.get("day_counter")
    counters = {"A365F": ql.Actual365Fixed, "A360": ql.Actual360}
    if name not in counters:
        raise CacheInputError("unsupported discount day counter")
    knots = tuple(snapshot["knots"])
    if len(knots) < 2 or knots[0] != (asof, 1.0):
        raise CacheInputError("discount snapshot needs an asof anchor and a pillar")
    if any(not isinstance(d, date) or not isfinite(float(df)) or float(df) <= 0 for d, df in knots):
        raise CacheInputError("discount snapshot knots must be dated positive factors")
    if any(b[0] <= a[0] for a, b in zip(knots, knots[1:])):
        raise CacheInputError("discount snapshot dates must increase")
    curve = ql.DiscountCurve([_ql_date(d, ql) for d, _ in knots], [float(df) for _, df in knots], counters[name]())
    curve.enableExtrapolation()
    return curve


def _calendar(convention: IborConvention, ql: Any) -> Any:
    if convention.calendar == "TARGET":
        return ql.TARGET()
    if convention.calendar == "UnitedKingdom":
        return ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    return ql.UnitedStates(ql.UnitedStates.Settlement)


def build_ibor_snapshot(context: BuildContext, registry: RiskFactorRegistry) -> dict[str, Any]:
    """Bootstrap a projection curve and return immutable-cache-compatible data.

    ``context.inputs`` contains ``convention``, ``quotes``, and the registry
    digest. Its single
    prerequisite is a distinct discount-curve snapshot. QuantLib objects are
    transient and never returned to the cache.
    """
    import QuantLib as ql

    if not isinstance(registry, RiskFactorRegistry) or context.inputs.get("registry_digest") != registry.digest:
        raise CacheInputError("risk-factor registry digest is missing or mismatched")

    convention = context.inputs["convention"]
    if not isinstance(convention, IborConvention) or SUPPORTED.get(convention.index_name) != convention:
        raise CacheInputError("unresolved or incompatible IBOR convention")
    if len(context.prerequisites) != 1:
        raise CacheInputError("projection curve requires one distinct discount prerequisite")
    discount_snapshot = next(iter(context.prerequisites.values()))
    discount = _discount(discount_snapshot, context.asof, convention, ql)
    quotes = tuple(context.inputs["quotes"])
    calendar = _calendar(convention, ql)
    currency = {"EUR": ql.EURCurrency, "GBP": ql.GBPCurrency, "USD": ql.USDCurrency}[convention.currency]()
    day_count = ql.Actual360() if convention.currency != "GBP" else ql.Actual365Fixed()
    fixed_count = ql.Thirty360(ql.Thirty360.BondBasis) if convention.fixed_day_count == "30/360" else ql.Actual365Fixed()
    frequency = ql.Annual if convention.fixed_frequency == "Annual" else ql.Semiannual
    old_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _ql_date(context.asof, ql)
    try:
        forward = ql.RelinkableYieldTermStructureHandle()
        index = ql.IborIndex(convention.index_name, ql.Period(convention.tenor_months, ql.Months),
                             convention.fixing_days, currency, calendar, ql.ModifiedFollowing,
                             False, day_count, forward)
        discount_handle = ql.YieldTermStructureHandle(discount)
        helpers = []
        seen_ids: set[str] = set()
        seen_pillars: set[date] = set()
        active = []
        for quote in quotes:
            if not isinstance(quote, IborQuote) or not quote.quote_id.strip() or quote.quote_id in seen_ids:
                raise CacheInputError("invalid or duplicate IBOR quote id")
            try:
                definition = registry.resolve(quote.factor)
            except (KeyError, ValueError) as exc:
                raise CacheInputError(f"unresolved IBOR risk factor for {quote.quote_id}") from exc
            if (definition.source_key != QuoteKey(quote.quote_id) or definition.currency != convention.currency
                    or definition.representation != "market_rate" or definition.unit != "decimal"
                    or definition.domain != "interest_rate" or quote.factor.kind != "INDEX_CURVE"
                    or quote.factor.qualifier != convention.index_name
                    or quote.factor.coordinate_value("instrument") != quote.kind
                    or quote.factor.coordinate_value("tenor") != quote.tenor
                    or quote.factor.coordinate_value("source") != quote.quote_id):
                raise CacheInputError("IBOR risk factor definition disagrees with quote or index")
            seen_ids.add(quote.quote_id)
            if quote.rate is None:
                if quote.optional:
                    continue
                raise CacheInputError(f"required IBOR quote {quote.quote_id} is missing")
            rate = float(quote.rate)
            if not isfinite(rate):
                raise CacheInputError("IBOR quote must be finite")
            if quote.kind == "deposit" and quote.tenor == f"{convention.tenor_months}M":
                helper = ql.DepositRateHelper(rate, index)
            elif quote.kind == "fra":
                match = re.fullmatch(r"(\d+)x(\d+)", quote.tenor)
                if match is None or int(match.group(2)) - int(match.group(1)) != convention.tenor_months:
                    raise CacheInputError("FRA tenor must match index tenor")
                helper = ql.FraRateHelper(rate, int(match.group(1)), index)
            elif quote.kind == "swap":
                match = re.fullmatch(r"([1-9]\d*)Y", quote.tenor)
                if match is None:
                    raise CacheInputError("swap tenor must be positive whole years")
                helper = ql.SwapRateHelper(rate, ql.Period(int(match.group(1)), ql.Years),
                                           calendar, frequency, ql.ModifiedFollowing, fixed_count,
                                           index, ql.QuoteHandle(), ql.Period(0, ql.Days), discount_handle)
            else:
                raise CacheInputError("unsupported quote kind or deposit tenor")
            pillar = _py_date(helper.pillarDate())
            if pillar in seen_pillars:
                raise CacheInputError(f"duplicate IBOR pillar {pillar}")
            seen_pillars.add(pillar)
            helpers.append(helper)
            active.append((quote, helper, pillar))
        if not helpers:
            raise CacheInputError("no active IBOR helpers")
        curve = ql.PiecewiseLogLinearDiscount(_ql_date(context.asof, ql), helpers, day_count)
        curve.enableExtrapolation()
        curve.discount(curve.maxDate())
        forward.linkTo(curve)
        diagnostics = helper_residuals(tuple({"quote_id": quote.quote_id, "kind": quote.kind,
                                              "pillar_date": pillar,
                                              "market_quote": float(quote.rate),
                                              "implied_quote": float(helper.impliedQuote()),
                                              "residual": float(helper.impliedQuote()) - float(quote.rate)}
                                             for quote, helper, pillar in active))
        knots = tuple((_py_date(d), float(curve.discount(d))) for d in curve.dates())
        return {"asof": context.asof, "currency": convention.currency, "index_name": convention.index_name,
                "discount_key": stable_digest(discount_snapshot), "day_counter": "A365F" if convention.currency == "GBP" else "A360", "knots": knots,
                "diagnostics": diagnostics}
    finally:
        ql.Settings.instance().evaluationDate = old_date


def runtime_ibor_curve(snapshot: Mapping[str, Any]) -> Any:
    """Recreate a disposable QuantLib projection curve from cached data."""
    import QuantLib as ql

    if snapshot.get("index_name") not in SUPPORTED or snapshot.get("day_counter") not in {"A360", "A365F"}:
        raise CacheInputError("unsupported projection snapshot")
    if snapshot.get("currency") != SUPPORTED[snapshot["index_name"]].currency:
        raise CacheInputError("projection snapshot currency differs from index")
    knots = tuple(snapshot["knots"])
    if len(knots) < 2 or knots[0] != (snapshot["asof"], 1.0):
        raise CacheInputError("projection snapshot requires asof and pillar")
    counter = ql.Actual365Fixed() if snapshot["day_counter"] == "A365F" else ql.Actual360()
    curve = ql.DiscountCurve([_ql_date(day, ql) for day, _ in knots],
                             [float(df) for _, df in knots], counter)
    curve.enableExtrapolation()
    return curve
