"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from typing import Callable, Mapping, Sequence
import re
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.errors import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, FXSwap, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket
from ingot.market.fx import (fx_spot_conversion_factor, fx_spot_conversion_path_factor,
                             physical_fx_forward_notional)
from ingot.scenario_identity import canonical_day_counter
from ingot.cashflows.ibor import compile_ibor_coupon, ql_ibor_coupon_projection_period, raw_fixing
from ingot.conventions.indices import find_index_override, make_index
from .ql_conventions import _date, _fx_adjusted_value_date, fx_value_date

CONTRACTUAL_PERIOD_FORWARD = "contractual-accrual-period-forward"
NAMED_INDEX_FORWARD = "named-index-forward"

# Only immutable serial dates and year fractions are kept between scenarios.
_ProjectionGeometry = dict[tuple[date, date], tuple[int, int, float]]
_AtParPeriods = dict[tuple[str, int, str], _ProjectionGeometry]
_GroupedSpecs = dict[tuple[str, int], list[CashflowSpec]]


def _group_specs(specs: tuple[CashflowSpec, ...]) -> _GroupedSpecs:
    grouped: _GroupedSpecs = {}
    for spec in specs:
        grouped.setdefault((spec.trade_id, spec.leg_no), []).append(spec)
    return grouped


def prepare_cashflow_evaluator(
    request: RunRequest, specs: tuple[CashflowSpec, ...],
) -> Callable[[BuiltMarket], tuple[CompiledCashflow | EvaluatedFXForward, ...]]:
    """Bind contractual payment and eligible projection geometry for one request.

    Read history, coupon projections, discount factors and FX from each market.
    Custom indices and mutable or joint fixing calendars resolve per scenario.
    """
    periods: _AtParPeriods = {}
    grouped = _group_specs(specs)
    payment_dates = {pay_date: _date(pay_date) for pay_date in {spec.pay_date for spec in specs}}

    def evaluate(market: BuiltMarket) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
        return _evaluate_cashflows(request, specs, market, at_par_periods=periods,
                                   grouped_specs=grouped, payment_dates=payment_dates)

    return evaluate


def evaluate_cashflows(
    request: RunRequest,
    specs: tuple[CashflowSpec, ...],
    built_market: BuiltMarket,
    *,
    projection_mode: str | None = None,
) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
    """Evaluate schedules using explicit selected curves, fixings and FX spots.

    A floating coupon uses an observed fixing when available. Missing past
    fixings fail closed; otherwise the simple forward is
    ``(DF(start) / DF(end) - 1) / index_accrual``. In the ORE at-par mode,
    resolve the coupon pricer's forecast dates with both the independently
    configured coupon lag and the index value-date lag; neither the paid
    accrual period nor the bare index maturity is necessarily that period.
    The spread is added only after the index rate is determined. Payment discounting uses the currency
    discount curve and contractual pay date.
    """
    return _evaluate_cashflows(request, specs, built_market, projection_mode=projection_mode)


def _evaluate_cashflows(
    request: RunRequest, specs: tuple[CashflowSpec, ...], built_market: BuiltMarket,
    *, projection_mode: str | None = None, at_par_periods: _AtParPeriods | None = None,
    grouped_specs: _GroupedSpecs | None = None, payment_dates: Mapping[date, ql.Date] | None = None,
) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
    if projection_mode is None:
        projection_mode = (CONTRACTUAL_PERIOD_FORWARD
                           if request.use_at_par_coupons_trades
                           else NAMED_INDEX_FORWARD)
    if projection_mode not in {CONTRACTUAL_PERIOD_FORWARD, NAMED_INDEX_FORWARD}:
        raise ValueError("projection_mode must explicitly select contractual or named-index forwards")
    if not isinstance(built_market, BuiltMarket):
        raise ValueError("market evaluation requires a prebuilt typed market")
    market = built_market
    if market.asof != request.context.asof:
        raise ValueError("built market asof does not match valuation context")
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    settings.evaluationDate = _date(request.context.asof)
    try:
        config = request.market_configuration
        discounts = {
            key.split(":", 1)[1]: str(info["curve_id"])
            for key, info in market.provenance.items()
            if key.startswith("discount:") and "curve_id" in info
        }
        fx_spots_asof = market.fx_spots_asof

        def fx_to_base(ccy: str) -> float:
            try:
                return fx_spot_conversion_factor(
                    fx_spots_asof, ccy, request.context.base_currency,
                )
            except ValueError as exc:
                raise UnsupportedInputError(str(exc)) from exc

        specs_by_trade_leg = _group_specs(specs) if grouped_specs is None else grouped_specs
        flows: list[CompiledCashflow | EvaluatedFXForward] = []
        evaluation_trades = tuple(
            component
            for trade in request.portfolio
            for component in (trade.components() if isinstance(trade, FXSwap) else (trade,))
        )
        for trade in evaluation_trades:
            if isinstance(trade, CapFloorTrade):
                continue
            if isinstance(trade, FXForward):
                value_date = _fx_adjusted_value_date(request, trade)
                maturity = _date(value_date)
                if value_date <= request.context.asof:
                    raise UnsupportedInputError(f"FX forward {trade.trade_id} must mature after the valuation date")
                factors: dict[str, float] = {}
                for ccy in (trade.bought_currency, trade.sold_currency):
                    curve_id = discounts.get(ccy)
                    if not curve_id or ccy not in market.discount_curves:
                        raise UnsupportedInputError(f"no supported discount curve for FX currency {ccy}")
                    factors[ccy] = market.discount_curves[ccy].discount(maturity)
                traded_spot = fx_spot_conversion_path_factor(
                    fx_spots_asof, trade.bought_currency, trade.sold_currency)
                fair_forward = traded_spot * factors[trade.bought_currency] / factors[trade.sold_currency]
                cash_fixing_forward = None
                if trade.settlement == "Cash":
                    index_pair = trade.fixing_index.split("-")[-2:]
                    direct_pair = [trade.bought_currency, trade.sold_currency]
                    inverse_pair = [trade.sold_currency, trade.bought_currency]
                    if index_pair not in (direct_pair, inverse_pair):
                        raise UnsupportedInputError(
                            f"FX fixing {trade.fixing_index} does not match "
                            f"{trade.bought_currency}/{trade.sold_currency}"
                        )
                    observed_fixing = market.fixings.get((trade.fixing_index, trade.fixing_date))
                    fixing_is_historical = (
                        trade.fixing_date < request.context.asof
                        or (trade.fixing_date == request.context.asof
                            and not request.imply_todays_fixings)
                    )
                    if fixing_is_historical:
                        if observed_fixing is None:
                            raise UnsupportedInputError(
                                f"missing required historical FX fixing {trade.fixing_index} "
                                f"for {trade.fixing_date.isoformat()}"
                            )
                        if observed_fixing <= 0:
                            raise UnsupportedInputError("historical FX fixing must be positive")
                        if index_pair == direct_pair:
                            cash_fixing_forward = observed_fixing
                        else:
                            cash_fixing_forward = 1.0 / observed_fixing
                    else:
                        cash_fixing_forward = None
                    convention = request.fx_spot_conventions.get(trade.trade_id) if request.fx_spot_conventions else None
                    if convention is None:
                        raise UnsupportedInputError(f"FX fixing convention for {trade.trade_id} was not resolved by the ORE adapter")
                    fixing_value_date = fx_value_date(trade.fixing_date, convention)
                    reference_value_date = fx_value_date(request.context.asof, convention)
                    fixing_value_date_ql = _date(fixing_value_date)
                    reference_value_date_ql = _date(reference_value_date)
                    # ORE's buildFxIndex(fxIndex, nonPayCcy, payCcy) resolves
                    # a quote in pay-currency / non-pay-currency orientation.
                    # FxIndex forecasts from the raw spot-settlement quote;
                    # the as-of rolled spot used by deliverable forwards is a
                    # different market value when the FX convention is spot-relative.
                    try:
                        index_spot = fx_spot_conversion_path_factor(
                            market.fx_spots_raw, trade.bought_currency, trade.sold_currency)
                    except ValueError as exc:
                        raise UnsupportedInputError(str(exc)) from exc
                    source_curve = market.discount_curves[trade.bought_currency]
                    target_curve = market.discount_curves[trade.sold_currency]
                    if cash_fixing_forward is None:
                        cash_fixing_forward = (
                            index_spot
                            * source_curve.discount(fixing_value_date_ql)
                            * target_curve.discount(reference_value_date_ql)
                            / (source_curve.discount(reference_value_date_ql)
                               * target_curve.discount(fixing_value_date_ql))
                        )
                    notional = (trade.sold_amount if trade.settlement_currency == trade.sold_currency
                                else trade.bought_amount)
                    notional_currency = trade.settlement_currency
                    npv_currency = trade.settlement_currency
                else:
                    notional, notional_currency = physical_fx_forward_notional(
                        trade.bought_currency, trade.bought_amount,
                        trade.sold_currency, trade.sold_amount, fair_forward)
                    npv_currency = trade.sold_currency
                flows.append(EvaluatedFXForward(
                    trade.trade_id, factors[trade.bought_currency], factors[trade.sold_currency],
                    fx_to_base(trade.bought_currency), fx_to_base(trade.sold_currency),
                    npv_currency, notional_currency, notional, value_date,
                    bought_fx_to_sold=traded_spot,
                    cash_fixing_forward=cash_fixing_forward,
                ))
                continue
            for leg_no, leg in enumerate(trade.legs):
                if leg.currency not in discounts:
                    raise ValueError(f"no discounting curve for {leg.currency} in market config {config}")
                disc_id = discounts[leg.currency]
                if leg.currency not in market.discount_curves:
                    raise ValueError(f"missing raw discount curve {disc_id}")
                discount_curve = market.discount_curves[leg.currency]
                conversion = fx_to_base(leg.currency)
                forward_curve = None
                at_par_index = None
                coupon_fixing_days = None
                leg_periods = None
                if leg.leg_type == "float":
                    if leg.index not in market.forwarding_curves:
                        raise ValueError(f"no supported forwarding curve configured for index {leg.index!r}")
                    forward_curve = market.forwarding_curves[leg.index]
                    if projection_mode == CONTRACTUAL_PERIOD_FORWARD:
                        try:
                            override = find_index_override(leg.index, tenor=leg.tenor,
                                                           overrides=market.index_overrides)
                            at_par_index = make_index(leg.index, tenor=leg.tenor, override=override)
                            coupon_fixing_days = (leg.fixing_days if leg.fixing_days_explicit
                                                  else at_par_index.fixingDays())
                            if at_par_periods is not None and override is None:
                                calendar = at_par_index.fixingCalendar()
                                name = calendar.name()
                                # A joint calendar's child calendars can change without
                                # appearing in the joint calendar's own edit history.
                                if (not name.startswith(("JoinHolidays(", "JoinBusinessDays("))
                                        and not calendar.addedHolidays() and not calendar.removedHolidays()):
                                    leg_periods = at_par_periods.setdefault((trade.trade_id, leg_no, name), {})
                        except ValueError as exc:
                            raise UnsupportedInputError(f"at-par coupon index is unsupported: {exc}") from exc
                for spec in specs_by_trade_leg.get((trade.trade_id, leg_no), []):
                    if (projection_mode == NAMED_INDEX_FORWARD
                            and not request.context.includes_swap_payment(spec.pay_date)):
                        continue
                    coupon = spec.fixed_rate
                    fixing_value = None
                    if spec.index is not None:
                        fixing_date = spec.fixing_date
                        assert fixing_date is not None and forward_curve is not None
                        if (request.context.include_asof_swap_payments
                                and spec.pay_date == request.context.asof
                                and fixing_date >= request.context.asof):
                            raise UnsupportedInputError(
                                "ordinary same-day floating payment requires a prior fixing date")
                        if projection_mode == NAMED_INDEX_FORWARD:
                            try:
                                named = compile_ibor_coupon(spec, coupon_day_count=leg.day_count,
                                                        index_tenor=leg.tenor,
                                                        index_override=find_index_override(spec.index, tenor=leg.tenor, overrides=market.index_overrides))
                            except ValueError as exc:
                                raise UnsupportedInputError(f"named-index coupon is unsupported: {exc}") from exc
                            if (spec.index_value_date != named.index_dates.value_date
                                    or spec.index_maturity_date != named.index_dates.maturity_date
                                    or spec.index_accrual is None
                                    or abs(spec.index_accrual - named.index_dates.index_accrual) > 1e-12
                                    or spec.index_day_count != named.index_dates.convention.day_count):
                                raise UnsupportedInputError("compiled named-index dates or accrual differ from index convention")
                            fixing_value = raw_fixing(
                                named, request.context.asof, market.fixings,
                                lambda value_date: forward_curve.discount(_date(value_date)),
                                today_policy="project" if request.imply_todays_fixings else "require",
                            )
                        else:
                            fixing_value = market.fixings.get((spec.index, fixing_date))
                            implied_key = f"fixing:{spec.index}:{request.context.asof.isoformat()}"
                            implied_today = (
                                fixing_date == request.context.asof
                                and market.provenance.get(implied_key, {}).get("origin")
                                == "implied-from-forward-curve"
                            )
                            if implied_today:
                                # The market-level as-of fixing is only a
                                # placeholder for an absent observation.  An
                                # at-par coupon must project over its own
                                # contractual index period, using this market
                                # (including any scenario-shifted curve).
                                fixing_value = None
                            if fixing_date < request.context.asof and fixing_value is None:
                                raise UnsupportedInputError(f"missing historical fixing {spec.index} for {fixing_date.isoformat()}")
                            if fixing_value is None:
                                assert at_par_index is not None and coupon_fixing_days is not None
                                geometry_key = (fixing_date, spec.accrual_end)
                                cached = leg_periods.get(geometry_key) if leg_periods is not None else None
                                if cached is None:
                                    try:
                                        start, end, index_accrual = ql_ibor_coupon_projection_period(
                                            at_par_index, _date(fixing_date), _date(spec.accrual_end),
                                            fixing_days=coupon_fixing_days, at_par=True)
                                    except ValueError as exc:
                                        raise UnsupportedInputError(
                                            f"at-par coupon projection is unsupported: {exc}") from exc
                                    if leg_periods is not None:
                                        leg_periods[geometry_key] = (
                                            start.serialNumber(), end.serialNumber(), index_accrual)
                                else:
                                    first, last, index_accrual = cached
                                    start, end = ql.Date(first), ql.Date(last)
                                df_start = forward_curve.discount(start)
                                df_end = forward_curve.discount(end)
                                fixing_value = (df_start / df_end - 1.0) / index_accrual
                        coupon = fixing_value + spec.spread
                    assert coupon is not None
                    payment_date = _date(spec.pay_date) if payment_dates is None else payment_dates[spec.pay_date]
                    discount_factor = discount_curve.discount(payment_date)
                    flows.append(CompiledCashflow(
                        spec.trade_id, spec.leg_no, spec.cashflow_no, spec.pay_date,
                        spec.accrual_start, spec.accrual_end, spec.accrual, spec.notional,
                        coupon, spec.payer, spec.currency, discount_factor,
                        spec.fixing_date, fixing_value, fx_to_base=conversion,
                        index_value_date=spec.index_value_date,
                        index_maturity_date=spec.index_maturity_date,
                        index_accrual=spec.index_accrual,
                    ))
        return tuple(flows)
    finally:
        settings.evaluationDate = old_evaluation_date
