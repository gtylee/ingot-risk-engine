"""Source-term bootstrap for cross-currency fixed/float swap helpers.

The kernel mirrors QuantExt's CrossCcyFixFloatSwapHelper: spot-sized fixed
notional, unit floating notional, initial/final exchanges, and a common
payment calendar. It deliberately accepts already resolved market roles and
conventions; XML parsing and dispatcher policy stay in the adapter layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.rate_helper_cashflows import (
    RateHelperCashflow, RateHelperCashflowGroup,
)
from ingot.market_builders.root_finding import solve_bisection


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


@dataclass(frozen=True, slots=True)
class FixedFloatCCSQuote:
    quote_key: str
    tenor: ql.Period
    rate: float

    def __post_init__(self) -> None:
        if (not self.quote_key or not isinstance(self.tenor, ql.Period)
                or not math.isfinite(self.rate)):
            raise ValueError("fixed-float cross-currency quote is invalid")


@dataclass(frozen=True, slots=True)
class FixedFloatCCSBootstrap:
    curve: ql.YieldTermStructure
    nodes: DiscountCurveNodes
    pillars: tuple[date, ...]
    implied_quotes: tuple[float, ...]
    helper_cashflows: tuple[RateHelperCashflowGroup, ...]


def bootstrap_fixed_float_ccs_curve(
    *,
    curve_id: str,
    asof: ql.Date,
    quotes: Sequence[FixedFloatCCSQuote],
    spot: float,
    fixed_currency: str,
    float_currency: str,
    fixed_frequency: ql.Frequency,
    fixed_day_counter: ql.DayCounter,
    fixed_convention: ql.BusinessDayConvention,
    payment_convention: ql.BusinessDayConvention | None = None,
    payment_calendar: ql.Calendar,
    settlement_days: int,
    float_index: ql.IborIndex,
    float_projection_curve: ql.YieldTermStructure,
    float_discount_curve: ql.YieldTermStructure,
    curve_day_counter: ql.DayCounter,
    base_currency: str,
    fx_spot_settlement_days: int = 0,
    fx_spot_calendar: ql.Calendar | None = None,
) -> FixedFloatCCSBootstrap:
    """Bootstrap fixed-currency discount factors from fixed/float swap quotes.

    The fixed leg is payer; the floating leg is receiver. The FX conversion
    follows CrossCcySwapEngine's spot-settlement discount ratio. The supplied
    projection and discount curves are resolved dependencies and are never
    modified. One log-linear discount node is solved at each helper maturity.
    """
    fixed, floating, base = (fixed_currency.upper(), float_currency.upper(),
                             base_currency.upper())
    pay_bdc = fixed_convention if payment_convention is None else payment_convention
    if (not curve_id or fixed == floating or base not in (fixed, floating)
            or not math.isfinite(spot) or spot <= 0
            or type(settlement_days) is not int or settlement_days < 0
            or type(fx_spot_settlement_days) is not int or fx_spot_settlement_days < 0
            or not isinstance(float_index, ql.IborIndex)
            or not isinstance(float_projection_curve, ql.YieldTermStructure)
            or not isinstance(float_discount_curve, ql.YieldTermStructure)
            or not isinstance(payment_calendar, ql.Calendar)
            or not isinstance(fixed_day_counter, ql.DayCounter)
            or not isinstance(curve_day_counter, ql.DayCounter)):
        raise ValueError("fixed-float cross-currency helper roles are incomplete")
    quote_rows = tuple(quotes)
    if not quote_rows or any(not isinstance(row, FixedFloatCCSQuote) for row in quote_rows):
        raise ValueError("fixed-float cross-currency quotes are empty or invalid")
    if len({row.quote_key for row in quote_rows}) != len(quote_rows):
        raise ValueError("fixed-float cross-currency quote keys are duplicated")

    prior_dates = [asof]
    prior_dfs = [1.0]
    pillars: list[date] = []
    implied_quotes: list[float] = []
    groups: list[RateHelperCashflowGroup] = []
    fx_calendar = fx_spot_calendar or payment_calendar
    spot_settlement = fx_calendar.advance(asof, fx_spot_settlement_days, ql.Days)
    index_handle = ql.RelinkableYieldTermStructureHandle()
    index = float_index.clone(index_handle)
    index_handle.linkTo(float_projection_curve)
    ql.Settings.instance().evaluationDate = asof

    for item in quote_rows:
        reference = payment_calendar.adjust(asof)
        start = payment_calendar.advance(reference, settlement_days, ql.Days)
        end = start + item.tenor
        fixed_schedule = ql.Schedule(
            start, end, ql.Period(fixed_frequency), payment_calendar,
            fixed_convention, fixed_convention, ql.DateGeneration.Backward, False)
        float_schedule = ql.Schedule(
            start, end, index.tenor(), payment_calendar,
            pay_bdc, pay_bdc, ql.DateGeneration.Backward, False)
        fixed_dates = tuple(fixed_schedule)
        float_dates = tuple(float_schedule)
        if len(fixed_dates) < 2 or len(float_dates) < 2:
            raise ValueError(f"{item.quote_key} helper schedules are incomplete")
        fixed_flows: list[tuple[ql.Date, float, float | None, float | None]] = [
            (payment_calendar.adjust(start, pay_bdc), spot, None, None),
        ]
        for left, right in zip(fixed_dates, fixed_dates[1:]):
            accrual = float(fixed_day_counter.yearFraction(left, right))
            fixed_flows.append((payment_calendar.adjust(right, pay_bdc),
                                -spot * item.rate * accrual, item.rate, accrual))
        fixed_flows.append((fixed_flows[-1][0], -spot, None, None))

        float_flows: list[tuple[ql.Date, float, float | None, float | None,
                                ql.Date | None, float | None]] = [
            (payment_calendar.adjust(start, pay_bdc), -1.0, None, None, None, None)]
        for left, right in zip(float_dates, float_dates[1:]):
            accrual = float(index.dayCounter().yearFraction(left, right))
            fixing_date = index.fixingDate(left)
            if fixing_date < asof or index.hasHistoricalFixing(fixing_date):
                fixing = float(index.fixing(fixing_date))
            else:
                # ORE builds IborCoupons in at-par mode for these helpers.
                # Forecast to the coupon's adjusted accrual end, which can be
                # earlier than the index's regular tenor maturity.
                value_date, projection_end, projection_accrual = (
                    ql_ibor_coupon_projection_period(
                        index, fixing_date, right,
                        fixing_days=index.fixingDays(), at_par=True))
                fixing = (
                    float_projection_curve.discount(value_date)
                    / float_projection_curve.discount(projection_end) - 1.0
                ) / projection_accrual
            float_flows.append((payment_calendar.adjust(right, pay_bdc),
                                accrual * fixing, fixing, accrual, fixing_date, fixing))
        float_flows.append((float_flows[-1][0], 1.0, None, None, None, None))

        pillar = max(fixed_flows[-1][0], float_flows[-1][0])
        if pillar <= prior_dates[-1]:
            raise ValueError(f"{item.quote_key} helper pillar is not increasing")

        # This engine's FX conversion is spot * D_fixed(spot-settle) /
        # D_float(spot-settle); it is independent of the candidate node.
        def candidate_curve(df: float) -> ql.YieldTermStructure:
            return DiscountCurveNodes(
                tuple(_date(day) for day in (*prior_dates, pillar)),
                tuple((*prior_dfs, df)),
            ).to_quantlib(curve_day_counter)

        def residual(df: float) -> float:
            candidate = candidate_curve(df)
            fx_to_fixed = (spot * candidate.discount(spot_settlement)
                           / float_discount_curve.discount(spot_settlement))
            fx_to_base = 1.0 if floating == base else fx_to_fixed
            fx_to_base_fixed = 1.0 if fixed == base else 1.0 / fx_to_fixed
            fixed_pv = sum(amount * float(candidate.discount(day)) for day, amount, _, _ in fixed_flows)
            float_pv = sum(amount * float(float_discount_curve.discount(day)) for day, amount, *_ in float_flows)
            # Convert both legs to configured base currency, then find par.
            return fixed_pv * fx_to_base_fixed + float_pv * fx_to_base

        root, err = solve_bisection(residual, 1e-8, 10.0, iterations=120)
        if abs(err) > 1e-6:
            raise ValueError(f"{item.quote_key} fixed-float helper calibration did not converge")
        root_curve = candidate_curve(root)
        root_fx = (spot * root_curve.discount(spot_settlement)
                   / float_discount_curve.discount(spot_settlement))
        fixed_to_base = 1.0 if fixed == base else 1.0 / root_fx
        fixed_annuity = spot * fixed_to_base * sum(
            accrual * float(root_curve.discount(pay))
            for pay, _, coupon, accrual in fixed_flows if coupon is not None
        )
        if not math.isfinite(fixed_annuity) or fixed_annuity <= 0:
            raise ValueError(f"{item.quote_key} fixed-leg annuity is invalid")
        implied_quotes.append(item.rate + residual(root) / fixed_annuity)
        prior_dates.append(pillar)
        prior_dfs.append(root)
        curve = DiscountCurveNodes(
            tuple(_date(day) for day in prior_dates), tuple(prior_dfs)
        ).to_quantlib(curve_day_counter)
        fx_to_fixed = (spot * curve.discount(spot_settlement)
                       / float_discount_curve.discount(spot_settlement))
        fx_to_base = 1.0 if floating == base else fx_to_fixed
        fx_to_base_fixed = 1.0 if fixed == base else 1.0 / fx_to_fixed

        rows: list[RateHelperCashflow] = []
        for leg_no, currency, flows, disc_curve in (
            (0, fixed, fixed_flows, curve),
            (1, floating, float_flows, float_discount_curve),
        ):
            for number, flow in enumerate(flows, 1):
                pay = flow[0]
                amount = flow[1] * 1_000_000.0
                df = float(disc_curve.discount(pay))
                if leg_no == 0:
                    _, _, coupon, accrual = flow
                    fixing_date, fixing_value = None, None
                else:
                    _, _, coupon, accrual, fixing_date, fixing_value = flow
                if coupon is None:
                    rows.append(RateHelperCashflow(leg_no, number, _date(pay), currency,
                        amount, df, "Notional"))
                else:
                    schedule = fixed_dates if leg_no == 0 else float_dates
                    schedule_index = number - 2
                    rows.append(RateHelperCashflow(
                        leg_no, number, _date(pay), currency, amount, df,
                        "InterestProjected" if fixing_date and fixing_date > asof else "Interest",
                        float(coupon), float(accrual), _date(schedule[schedule_index]),
                        _date(schedule[schedule_index + 1]), 0.0,
                        _date(fixing_date) if fixing_date else None, fixing_value, 1_000_000.0,
                    ))
        fx_rates = ((fixed, float(fx_to_base_fixed)), (floating, float(fx_to_base)))
        groups.append(RateHelperCashflowGroup(curve_id, "XCCY Fix-Float Swap",
            base, fx_rates, item.quote_key, _date(pillar), tuple(rows)))
        pillars.append(_date(pillar))

    nodes = DiscountCurveNodes(tuple(_date(day) for day in prior_dates), tuple(prior_dfs))
    final_curve = nodes.to_quantlib(curve_day_counter)
    return FixedFloatCCSBootstrap(
        final_curve, nodes, tuple(pillars), tuple(implied_quotes), tuple(groups))


__all__ = ["FixedFloatCCSQuote", "FixedFloatCCSBootstrap", "bootstrap_fixed_float_ccs_curve"]
