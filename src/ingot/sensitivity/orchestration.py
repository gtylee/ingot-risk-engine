"""Bounded quote-rebuild sensitivity over immutable EUR curve snapshots."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType

from ingot.market_graph import (DependencyNode, MarketBuildCache, MarketDependencyGraph,
                                build_eur_discount_snapshot)
from ingot.market_graph.cache import stable_digest
from ingot.market_graph import runtime_eur_discount_curve
from ingot.market_builders.ibor import runtime_ibor_curve
from ingot.conventions.daycounts import day_counter
from ingot.domain import EvaluatedFXForward, FXForward, Swap
from ingot.risk_factors import QuoteKey, RiskFactorKey
from ingot.sensitivity.resolver import ResolvedShift, UnsupportedSensitivityError
from ingot.sensitivity.coupon_mode import coupon_mode


@dataclass(frozen=True, slots=True)
class RepricedScenario:
    key: RiskFactorKey | None
    direction: str
    npv: float
    fingerprint: str
    rebuilt: int
    reused: int


@dataclass(frozen=True, slots=True)
class RepricedFactor:
    shift: ResolvedShift
    actual_shift: float
    delta_pnl: float
    gamma_pnl: float | None


@dataclass(frozen=True, slots=True)
class RepricingResult:
    base_npv: float
    factors: tuple[RepricedFactor, ...]
    scenarios: tuple[RepricedScenario, ...]
    valuation_mode: str = "pricing_only_no_model"


def reprice_sensitivities(*, asof: date, shifts: Sequence[ResolvedShift],
                          base_quotes: Mapping[RiskFactorKey, float],
                          eur_convention: str,
                          price: Callable[[Mapping[str, object], Mapping[RiskFactorKey, float]], float],
                          compute_gamma: bool,
                          cache: MarketBuildCache | None = None) -> RepricingResult:
    """Rebuild EUR zero quotes; pass oriented FX quote values to a pure pricer.

    The pricing callback receives an immutable EUR curve data snapshot and an
    immutable mapping of FX spots. It must construct disposable runtime objects.
    No model calibration or live QuantLib object enters the cache.
    """
    if not isinstance(compute_gamma, bool) or not callable(price):
        raise ValueError("explicit gamma flag and pricing callback required")
    specs = tuple(shifts)
    if not specs or len({s.key for s in specs}) != len(specs):
        raise ValueError("unique resolved shifts required")
    base = dict(base_quotes)
    if not base or any(not isinstance(k, RiskFactorKey) or isinstance(v, bool)
                       or not isinstance(v, (int, float)) or not isfinite(float(v)) for k, v in base.items()):
        raise ValueError("finite semantic base quotes required")
    if any(key.kind == "FX_SPOT" and value <= 0 for key, value in base.items()):
        raise ValueError("FX spot base quotes must be positive")
    for spec in specs:
        if spec.key not in base or spec.kind not in {"absolute", "relative"} or spec.scheme not in {"forward", "backward", "central"}:
            raise UnsupportedSensitivityError("shift key, kind or scheme is unsupported")
        if spec.key.kind not in {"DISCOUNT_CURVE", "FX_SPOT"} or not isinstance(spec.source_key, QuoteKey):
            raise UnsupportedSensitivityError("only raw quote rebuilds are supported")
    curve_quotes = {key: value for key, value in base.items() if key.kind == "DISCOUNT_CURVE"}
    if not curve_quotes or any(key.qualifier != "EUR" for key in curve_quotes):
        raise UnsupportedSensitivityError("one EUR discount quote set is required")
    actual_shifts: dict[RiskFactorKey, float] = {}
    for spec in specs:
        h = spec.size * (base[spec.key] if spec.kind == "relative" else 1.0)
        if not isfinite(h) or h <= 0:
            raise UnsupportedSensitivityError("actual shift must be positive and finite")
        if spec.key.kind == "FX_SPOT":
            if not isfinite(base[spec.key] + h) or (compute_gamma or spec.scheme != "forward") and base[spec.key] - h <= 0:
                raise UnsupportedSensitivityError("FX spot bumped quotes must remain positive and finite")
        actual_shifts[spec.key] = h
    graph = MarketDependencyGraph((DependencyNode("eur_discount", "EUR", "1", "zero-rate-v1",
                                                  input_keys=("eur_quotes", "eur_convention")),))
    plan = graph.build_plan(asof)
    market_cache = cache if cache is not None else MarketBuildCache()
    scenarios: list[RepricedScenario] = []

    def evaluate(key: RiskFactorKey | None, direction: str, quotes: dict[RiskFactorKey, float]) -> float:
        result = market_cache.build(plan, {"eur_quotes": {k: v for k, v in quotes.items()
                                                         if k.kind == "DISCOUNT_CURVE"},
                                           "eur_convention": eur_convention},
                                    {"eur_discount": build_eur_discount_snapshot})
        fx = MappingProxyType({k: v for k, v in quotes.items() if k.kind == "FX_SPOT"})
        npv = float(price(result.values["eur_discount"], fx))
        if not isfinite(npv):
            raise ValueError("pricing callback returned non-finite NPV")
        fingerprint = stable_digest((result.semantic_fingerprint, fx))
        scenarios.append(RepricedScenario(key, direction, npv, fingerprint,
                                          result.rebuilt_count, result.reused_count))
        return npv

    base_npv = evaluate(None, "base", base)
    factors: list[RepricedFactor] = []
    for spec in specs:
        h = actual_shifts[spec.key]
        up = dict(base)
        up[spec.key] += h
        up_npv = evaluate(spec.key, "up", up)
        down_npv = None
        if compute_gamma or spec.scheme != "forward":
            down = dict(base)
            down[spec.key] -= h
            down_npv = evaluate(spec.key, "down", down)
        if spec.scheme == "forward":
            delta = up_npv - base_npv
        elif spec.scheme == "backward":
            assert down_npv is not None
            delta = base_npv - down_npv
        else:
            assert down_npv is not None
            delta = (up_npv - down_npv) / 2
        gamma = None if not compute_gamma else up_npv - 2 * base_npv + down_npv
        factors.append(RepricedFactor(spec, h, delta, gamma))
    return RepricingResult(base_npv, tuple(factors), tuple(scenarios))


def eur_fx_forward_pricer(trade: FXForward, evaluated: EvaluatedFXForward,
                          spot_key: RiskFactorKey, asof: date
                          ) -> Callable[[Mapping[str, object], Mapping[RiskFactorKey, float]], float]:
    """Price a resolved deliverable USD/EUR forward in EUR.

    The EUR curve is rebuilt; the evaluated USD discount factor is bound to the
    evaluated settlement date. The spot is EUR per USD.
    """
    if (not isinstance(trade, FXForward) or not isinstance(evaluated, EvaluatedFXForward)
            or {trade.bought_currency, trade.sold_currency} != {"EUR", "USD"}
            or spot_key != RiskFactorKey("FX_SPOT", "USD/EUR")
            or evaluated.trade_id != trade.trade_id or evaluated.npv_currency != trade.sold_currency
            or evaluated.notional_currency != "EUR"
            or evaluated.notional != (trade.bought_amount if trade.bought_currency == "EUR" else trade.sold_amount)
            or evaluated.maturity is None or evaluated.maturity < trade.maturity
            or evaluated.maturity <= asof):
        raise UnsupportedSensitivityError("EUR/USD forward requires an unsettled evaluated contract and USD/EUR spot")
    foreign_discount_factor = (evaluated.bought_discount_factor if trade.bought_currency == "USD"
                               else evaluated.sold_discount_factor)
    settlement = evaluated.maturity

    def price(curve_snapshot: Mapping[str, object], spots: Mapping[RiskFactorKey, float]) -> float:
        import QuantLib as ql
        if curve_snapshot["asof"] != asof:
            raise UnsupportedSensitivityError("FX forward market asof differs from evaluated contract")
        curve = runtime_eur_discount_curve(curve_snapshot)
        maturity = ql.Date(settlement.day, settlement.month, settlement.year)
        eur_df = curve.discount(maturity)
        spot = spots[spot_key]
        bought = trade.bought_amount * (eur_df if trade.bought_currency == "EUR" else foreign_discount_factor * spot)
        sold = trade.sold_amount * (eur_df if trade.sold_currency == "EUR" else foreign_discount_factor * spot)
        return bought - sold

    return price


def euribor_swap_pricer(trade: Swap, projection_snapshot: Mapping[str, object],
                        *, use_at_par_coupons: bool = True
                        ) -> Callable[[Mapping[str, object], Mapping[RiskFactorKey, float]], float]:
    """Price a future-start EURIBOR-6M vanilla swap with frozen projection data."""
    if not isinstance(use_at_par_coupons, bool):
        raise UnsupportedSensitivityError("explicit boolean trade coupon policy required")
    if not isinstance(projection_snapshot, Mapping):
        raise UnsupportedSensitivityError("immutable projection snapshot data required")
    # The market cache returns nested mapping proxies in diagnostics. Pricing
    # needs only scalar metadata and immutable knot pairs, copied here so a
    # caller cannot mutate the projection after creating the callback.
    projection_snapshot = MappingProxyType({key: deepcopy(projection_snapshot[key])
        for key in ("asof", "currency", "index_name", "day_counter", "knots")})
    stable_digest(projection_snapshot)
    if not isinstance(trade, Swap) or len(trade.legs) != 2:
        raise UnsupportedSensitivityError("exactly two swap legs required")
    fixed = next((leg for leg in trade.legs if leg.leg_type == "fixed"), None)
    floating = next((leg for leg in trade.legs if leg.leg_type == "float"), None)
    if (fixed is None or floating is None or fixed.currency != "EUR" or floating.currency != "EUR"
            or fixed.start != floating.start or fixed.end != floating.end
            or fixed.tenor != "1Y" or floating.tenor != "6M" or fixed.day_count != "30/360"
            or fixed.calendar != "TARGET" or floating.calendar != "TARGET"
            or fixed.convention != "ModifiedFollowing" or floating.convention != "ModifiedFollowing"
            or fixed.term_convention != "ModifiedFollowing" or floating.term_convention != "ModifiedFollowing"
            or floating.day_count != "A360" or floating.fixing_days != 2
            or floating.index != "EUR-EURIBOR-6M" or floating.spread != 0
            or fixed.notional != floating.notional or fixed.payer == floating.payer
            or projection_snapshot.get("index_name") != "EUR-EURIBOR-6M"
            or projection_snapshot.get("currency") != "EUR"
            or projection_snapshot.get("asof") is None
            or fixed.start <= projection_snapshot["asof"]):
        raise UnsupportedSensitivityError("swap is outside future-start EURIBOR-6M vanilla subset")
    import QuantLib as ql
    start = ql.Date(fixed.start.day, fixed.start.month, fixed.start.year)
    end = ql.Date(fixed.end.day, fixed.end.month, fixed.end.year)
    calendar = ql.TARGET()
    fixed_schedule = ql.Schedule(start, end, ql.Period(1, ql.Years), calendar,
                                 ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    float_schedule = ql.Schedule(start, end, ql.Period(6, ql.Months), calendar,
                                 ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    index_for_dates = ql.Euribor6M()
    with coupon_mode(use_at_par_coupons):
        date_swap = ql.VanillaSwap(ql.VanillaSwap.Payer if fixed.payer else ql.VanillaSwap.Receiver,
                                   fixed.notional, fixed_schedule, fixed.fixed_rate,
                                   day_counter("30/360"), float_schedule, index_for_dates, 0.0,
                                   index_for_dates.dayCounter())
    coupon_fixings = tuple(ql.as_floating_rate_coupon(coupon).fixingDate()
                           for coupon in date_swap.floatingLeg())
    asof = projection_snapshot["asof"]
    asof_ql = ql.Date(asof.day, asof.month, asof.year)
    if not coupon_fixings or any(fixing <= asof_ql for fixing in coupon_fixings):
        raise UnsupportedSensitivityError("swap coupon fixing is on or before asof; observed fixing policy required")

    def price(curve_snapshot: Mapping[str, object], _spots: Mapping[RiskFactorKey, float]) -> float:
        import QuantLib as ql
        if curve_snapshot["asof"] != projection_snapshot["asof"]:
            raise UnsupportedSensitivityError("discount and projection asof differ")
        old_date = ql.Settings.instance().evaluationDate
        ql.Settings.instance().evaluationDate = ql.Date(curve_snapshot["asof"].day,
                                                       curve_snapshot["asof"].month,
                                                       curve_snapshot["asof"].year)
        try:
            with coupon_mode(use_at_par_coupons):
                discount = runtime_eur_discount_curve(curve_snapshot)
                projection = runtime_ibor_curve(projection_snapshot)
                index = ql.Euribor6M(ql.YieldTermStructureHandle(projection))
                vanilla = ql.VanillaSwap(ql.VanillaSwap.Payer if fixed.payer else ql.VanillaSwap.Receiver,
                                        fixed.notional, fixed_schedule, fixed.fixed_rate,
                                        day_counter("30/360"), float_schedule, index, 0.0, index.dayCounter())
                vanilla.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(discount)))
                return vanilla.NPV()
        finally:
            ql.Settings.instance().evaluationDate = old_date

    return price
