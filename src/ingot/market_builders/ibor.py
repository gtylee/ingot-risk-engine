"""Historical EUR/GBP/USD dual-curve deposit, FRA, and swap bootstrap."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
import re
from typing import Any, Mapping

from ingot.market_builders.diagnostics import helper_residuals
from ingot.market_graph import BuildContext, CacheInputError, stable_digest
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index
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
    "GBP-LIBOR-3M": IborConvention("GBP", "GBP-LIBOR-3M", 3, 0, "UK", "Annual", "A365"),
    # Closed profiles copied from pinned ORE Swap conventions. USD-3M uses
    # the joint US/UK calendar, not the US calendar alone.
    "USD-LIBOR-3M": IborConvention("USD", "USD-LIBOR-3M", 3, 2, "US,UK", "Semiannual", "30/360"),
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


def _discount(snapshot: Mapping[str, Any], asof: date, convention: IborConvention,
              allow_extrapolation: bool, ql: Any) -> Any:
    if (snapshot.get("asof") != asof or snapshot.get("currency") != convention.currency
            or "index_name" in snapshot):
        raise CacheInputError("discount snapshot asof/currency differs from projection convention")
    name = snapshot.get("day_counter")
    if name not in {"A365F", "A360"}:
        raise CacheInputError("unsupported discount day counter")
    knots = tuple(snapshot["knots"])
    if len(knots) < 2 or knots[0] != (asof, 1.0):
        raise CacheInputError("discount snapshot needs an asof anchor and a pillar")
    if any(not isinstance(d, date) or not isfinite(float(df)) or float(df) <= 0 for d, df in knots):
        raise CacheInputError("discount snapshot knots must be dated positive factors")
    if any(b[0] <= a[0] for a, b in zip(knots, knots[1:])):
        raise CacheInputError("discount snapshot dates must increase")
    curve = ql.DiscountCurve([_ql_date(d, ql) for d, _ in knots], [float(df) for _, df in knots], day_counter(name))
    if allow_extrapolation:
        curve.enableExtrapolation()
    return curve


def _calendar(convention: IborConvention, ql: Any) -> Any:
    factories = {
        "TARGET": ql.TARGET,
        "UK": ql.UnitedKingdom,
        "UNITEDKINGDOM": ql.UnitedKingdom,
        "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
    }
    parts = tuple(value.strip().upper() for value in convention.calendar.split(","))
    if not parts or any(not part for part in parts):
        raise CacheInputError("IBOR fixed calendar must be explicit")
    try:
        calendars = tuple(factories[part]() for part in parts)
    except KeyError as exc:
        raise CacheInputError(f"unsupported IBOR fixed calendar {exc.args[0]}") from exc
    result = calendars[0]
    for calendar in calendars[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result


def _named_index(convention: IborConvention, forward: Any, ql: Any) -> Any:
    """Use the named index's own fixing calendar, maturity and EOM rules."""
    name = convention.index_name
    if name.startswith(("EUR-", "GBP-")):
        resolved = resolve_index(name, tenor=f"{convention.tenor_months}M")
        if resolved.currency != convention.currency or resolved.fixing_days != convention.fixing_days:
            raise CacheInputError("named index differs from declared IBOR convention")
    if name == "EUR-EURIBOR-3M":
        index = ql.Euribor3M(forward)
    elif name == "EUR-EURIBOR-6M":
        index = ql.Euribor6M(forward)
    elif name == "GBP-LIBOR-3M":
        index = ql.GBPLibor(ql.Period(3, ql.Months), forward)
    elif name == "USD-LIBOR-3M":
        index = ql.USDLibor(ql.Period(3, ql.Months), forward)
    else:
        raise CacheInputError("unsupported named IBOR index")
    if index.fixingDays() != convention.fixing_days:
        raise CacheInputError("named index fixing lag differs from declared convention")
    return index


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
    allow_extrapolation = context.inputs.get("discount_extrapolate")
    if not isinstance(allow_extrapolation, bool):
        raise CacheInputError("discount_extrapolate must be an explicit boolean")
    discount = _discount(discount_snapshot, context.asof, convention, allow_extrapolation, ql)
    quotes = tuple(context.inputs["quotes"])
    calendar = _calendar(convention, ql)
    fixed_count = day_counter(convention.fixed_day_count)
    frequency = ql.Annual if convention.fixed_frequency == "Annual" else ql.Semiannual
    old_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _ql_date(context.asof, ql)
    try:
        forward = ql.RelinkableYieldTermStructureHandle()
        index = _named_index(convention, forward, ql)
        day_count = index.dayCounter()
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
            if quote.kind == "swap" and not allow_extrapolation and helper.latestDate() > discount.maxDate():
                raise CacheInputError("discount curve horizon is shorter than swap helper")
            if pillar in seen_pillars:
                raise CacheInputError(f"duplicate IBOR pillar {pillar}")
            seen_pillars.add(pillar)
            helpers.append(helper)
            active.append((quote, helper, pillar))
        if not helpers:
            raise CacheInputError("no active IBOR helpers")
        curve = ql.PiecewiseLogLinearDiscount(_ql_date(context.asof, ql), helpers, day_count)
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
    counter = day_counter(snapshot["day_counter"])
    curve = ql.DiscountCurve([_ql_date(day, ql) for day, _ in knots],
                             [float(df) for _, df in knots], counter)
    return curve
