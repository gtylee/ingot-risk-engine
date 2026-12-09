"""Typed, source-agnostic snapshots from live calibrated QuantLib helpers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Mapping

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class RateHelperCashflow:
    """One already valued row from a calibrated QuantLib rate helper."""

    leg_no: int
    cashflow_no: int
    pay_date: date
    currency: str
    amount: float
    discount_factor: float
    flow_type: str
    coupon: float | None = None
    accrual: float | None = None
    accrual_start_date: date | None = None
    accrual_end_date: date | None = None
    accrued_amount: float | None = None
    fixing_date: date | None = None
    fixing_value: float | None = None
    notional: float | None = None

    def __post_init__(self) -> None:
        currency = self.currency.upper()
        numbers = (self.amount, self.discount_factor) + tuple(
            value for value in (self.coupon, self.accrual, self.accrued_amount,
                                self.fixing_value, self.notional)
            if value is not None
        )
        if (isinstance(self.leg_no, bool) or not isinstance(self.leg_no, int)
                or isinstance(self.cashflow_no, bool) or not isinstance(self.cashflow_no, int)
                or self.leg_no < 0 or self.cashflow_no < 1
                or len(currency) != 3 or not currency.isalpha()
                or not all(math.isfinite(value) for value in numbers)
                or self.discount_factor < 0
                or self.flow_type not in {"Interest", "InterestProjected", "Notional"}
                or (self.flow_type != "Notional" and any(value is None for value in (
                    self.coupon, self.accrual, self.accrual_start_date,
                    self.accrual_end_date, self.accrued_amount, self.notional)))
                or (self.flow_type == "Notional" and any(value is not None for value in (
                    self.coupon, self.accrual, self.accrual_start_date,
                    self.accrual_end_date, self.accrued_amount, self.notional)))
                or ((self.fixing_date is None) != (self.fixing_value is None))):
            raise ValueError("raw rate-helper cashflow is incomplete")
        for value in (self.pay_date, self.accrual_start_date,
                      self.accrual_end_date, self.fixing_date):
            if value is not None and not isinstance(value, date):
                raise ValueError("raw rate-helper cashflow date is invalid")
        object.__setattr__(self, "currency", currency)


@dataclass(frozen=True, slots=True)
class RateHelperCashflowGroup:
    """Computed helper rows bound to their selected curve and FX role."""

    curve_id: str
    helper_type: str
    base_currency: str
    fx_rates_to_base: tuple[tuple[str, float], ...]
    quote_key: str
    pillar_date: date
    cashflows: tuple[RateHelperCashflow, ...]

    def __post_init__(self) -> None:
        base = self.base_currency.upper()
        rates = tuple((currency.upper(), float(rate))
                      for currency, rate in self.fx_rates_to_base)
        rows = tuple(self.cashflows)
        keys = [(row.leg_no, row.cashflow_no) for row in rows]
        currencies = {row.currency for row in rows}
        if (not self.curve_id or not self.helper_type or not self.quote_key
                or not isinstance(self.pillar_date, date)
                or len(base) != 3 or not base.isalpha()
                or len({currency for currency, _ in rates}) != len(rates)
                or any(len(currency) != 3 or not currency.isalpha()
                       or not math.isfinite(rate) or rate <= 0 for currency, rate in rates)
                or base not in {currency for currency, _ in rates}
                or not currencies <= {currency for currency, _ in rates}
                or not rows or len(keys) != len(set(keys))
                or any(not isinstance(row, RateHelperCashflow) for row in rows)):
            raise ValueError("rate-helper cashflow group is incomplete")
        object.__setattr__(self, "base_currency", base)
        object.__setattr__(self, "fx_rates_to_base", rates)
        object.__setattr__(self, "cashflows", rows)


def _as_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def rate_helper_cashflows(
    curve_id: str,
    quote_key: str,
    quote: float,
    helper: ql.RateHelper,
    index_hint: ql.IborIndex | None,
    *,
    asof: ql.Date,
    curve: ql.YieldTermStructure,
    discount_curve: ql.YieldTermStructure,
    base_currency: str,
    deposit_day_counter: ql.DayCounter | None = None,
) -> RateHelperCashflowGroup | None:
    """Snapshot supported helper instruments before their temporary curve expires."""
    helper_types = {
        "DepositRateHelper": "Deposit",
        "FraRateHelper": "FRA",
        "OISRateHelper": "OIS",
        "SwapRateHelper": "Swap",
        "IborIborBasisSwapRateHelper": "Tenor Basis Swap",
        "FuturesRateHelper": "Short MM Future",
        "OvernightIndexFutureRateHelper": "Short OI Future",
    }
    helper_type = helper_types.get(type(helper).__name__)
    if helper_type is None:
        return None

    currency = base_currency.upper()
    # ORE reports money-market/FRA helpers on their projection curve. Swaps and
    # tenor-basis helpers use the selected configured discount curve.
    report_discount_curve = (
        curve if helper_type in {"Deposit", "FRA", "Short MM Future", "Short OI Future"} else discount_curve
    )
    rows: list[RateHelperCashflow] = []

    def discount_factor(pay_date: ql.Date) -> float:
        return 0.0 if pay_date < asof else float(report_discount_curve.discount(pay_date))

    def notional_flow(leg_no: int, cashflow_no: int, pay_date: ql.Date,
                      amount_per_unit: float) -> None:
        rows.append(RateHelperCashflow(
            leg_no, cashflow_no, _as_date(pay_date), currency,
            amount_per_unit * 1_000_000.0, discount_factor(pay_date), "Notional",
        ))

    def coupon_flow(leg_no: int, cashflow_no: int, flow: ql.CashFlow,
                    payer_sign: float, *, fixed_quote: float | None = None,
                    spread_override: float = 0.0,
                    fixing_value_override: float | None = None) -> None:
        coupon = ql.as_coupon(flow)
        accrual = float(coupon.accrualPeriod())
        nominal = float(coupon.nominal())
        if nominal <= 0.0:
            raise ValueError(f"{quote_key} helper coupon has non-positive nominal")
        rate = (float(coupon.rate()) + spread_override
                if fixed_quote is None else fixed_quote)
        amount = accrual * rate * payer_sign * 1_000_000.0
        fixing_date = None
        fixing_value = None
        flow_type = "Interest"
        if fixed_quote is None:
            try:
                floating = ql.as_floating_rate_coupon(flow)
                ql_fixing_date = floating.fixingDate()
                fixing_date = _as_date(ql_fixing_date)
                gearing = float(floating.gearing())
                if gearing == 0.0:
                    raise ValueError("floating coupon gearing is zero")
                fixing_value = (
                    fixing_value_override
                    if fixing_value_override is not None else
                    (float(floating.rate()) - float(floating.spread())) / gearing
                )
                if ql_fixing_date > asof:
                    flow_type = "InterestProjected"
            except (RuntimeError, TypeError, AttributeError):
                fixing_date = None
                fixing_value = None
        accrued = (
            0.0 if asof <= coupon.accrualStartDate()
            else float(coupon.accruedAmount(asof)) * payer_sign
            * (1_000_000.0 / nominal)
        )
        rows.append(RateHelperCashflow(
            leg_no, cashflow_no, _as_date(flow.date()), currency, amount,
            discount_factor(flow.date()), flow_type, rate, accrual,
            _as_date(coupon.accrualStartDate()), _as_date(coupon.accrualEndDate()),
            accrued, fixing_date, fixing_value, 1_000_000.0,
        ))

    if helper_type == "Deposit":
        day_counter = (deposit_day_counter if deposit_day_counter is not None else
                       index_hint.dayCounter() if index_hint is not None else None)
        if day_counter is None:
            raise ValueError(f"{quote_key} deposit helper has no resolved day count")
        start = helper.earliestDate()
        end = helper.maturityDate()
        # ORE reports the DepositRateHelper's own synthetic IborCoupon,
        # whose settlement days come from the quote rather than the market
        # index. Its fixing is as-of and its rate is the helper implied quote.
        # Reconstruct that coupon without looking up unrelated history.
        accrual = float(day_counter.yearFraction(start, end))
        rate = float(helper.impliedQuote())
        rows.append(RateHelperCashflow(
            0, 1, _as_date(end), currency, rate * accrual * 1_000_000.0,
            discount_factor(end), "Interest", rate, accrual,
            _as_date(start), _as_date(end), 0.0, _as_date(asof), rate, 1_000_000.0,
        ))
        notional_flow(0, 2, end, 1.0)
        notional_flow(0, 3, asof, -1.0)
    elif helper_type == "FRA":
        if index_hint is None:
            raise ValueError(f"{quote_key} FRA helper has no resolved index")
        start = helper.earliestDate()
        end = helper.maturityDate()
        index = index_hint.clone(ql.YieldTermStructureHandle(curve))
        coupon = ql.IborCoupon(end, 1.0, start, end, index.fixingDays(), index)
        ql.setCouponPricer([coupon], ql.BlackIborCouponPricer())
        accrual = float(coupon.accrualPeriod())
        implied_rate = float(helper.impliedQuote())
        coupon_flow(0, 1, coupon, 1.0,
                    spread_override=implied_rate - float(coupon.rate()),
                    fixing_value_override=implied_rate)
        notional_flow(0, 2, end, 1.0)
        notional_flow(0, 3, start, -1.0)
        rows.append(RateHelperCashflow(
            1, 1, _as_date(end), currency, -quote * accrual * 1_000_000.0,
            discount_factor(end), "Interest", quote, accrual,
            _as_date(start), _as_date(end), 0.0, None, None, 1_000_000.0,
        ))
        notional_flow(1, 2, end, -1.0)
        notional_flow(1, 3, start, 1.0)
    elif helper_type in {"Short MM Future", "Short OI Future"}:
        if index_hint is None:
            raise ValueError("future helper ledger requires its resolved index")
        start = helper.earliestDate()
        end = helper.maturityDate()
        # Native helper report publishes two synthetic deposit-like legs:
        # independently implied price and quoted price, both on 100 scale.
        for leg_no, rate, sign in ((0, 1. - float(helper.impliedQuote()) / 100., 1.),
                                    (1, 1. - quote / 100., -1.)):
            fixed = ql.FixedRateCoupon(end, 1., rate, index_hint.dayCounter(), start, end)
            coupon_flow(leg_no, 1, fixed, sign, fixed_quote=rate)
            notional_flow(leg_no, 2, end, sign)
            notional_flow(leg_no, 3, start, -sign)
    elif helper_type in {"OIS", "Swap"}:
        swap = helper.swap()
        for leg_no, (leg, sign, fixed) in enumerate((
            (swap.fixedLeg(), 1.0, True), (swap.floatingLeg(), -1.0, False),
        )):
            for cashflow_no, flow in enumerate(leg, 1):
                coupon_flow(leg_no, cashflow_no, flow, sign,
                            fixed_quote=quote if fixed else None)
    else:
        swap = helper.swap()
        if swap.numberOfLegs() != 2:
            raise ValueError(f"{quote_key} tenor basis helper does not have two legs")
        implied_spread = float(helper.impliedQuote())
        for leg_no, sign in ((0, 1.0), (1, -1.0)):
            for cashflow_no, flow in enumerate(swap.leg(leg_no), 1):
                coupon_flow(
                    leg_no, cashflow_no, flow, sign,
                    spread_override=implied_spread if leg_no == 0 else 0.0,
                )

    return RateHelperCashflowGroup(
        curve_id, helper_type, currency, ((currency, 1.0),), quote_key,
        _as_date(helper.latestDate()), tuple(rows),
    )


def rate_helper_cashflow_group_to_dict(group: RateHelperCashflowGroup) -> dict:
    """Serialize the immutable worker value without QuantLib objects."""
    return {
        "curve_id": group.curve_id,
        "helper_type": group.helper_type,
        "base_currency": group.base_currency,
        "fx_rates_to_base": group.fx_rates_to_base,
        "quote_key": group.quote_key,
        "pillar_date": group.pillar_date.isoformat(),
        "cashflows": [{
            "leg_no": row.leg_no,
            "cashflow_no": row.cashflow_no,
            "pay_date": row.pay_date.isoformat(),
            "currency": row.currency,
            "amount": row.amount,
            "discount_factor": row.discount_factor,
            "flow_type": row.flow_type,
            "coupon": row.coupon,
            "accrual": row.accrual,
            "accrual_start_date": row.accrual_start_date.isoformat()
                if row.accrual_start_date else None,
            "accrual_end_date": row.accrual_end_date.isoformat()
                if row.accrual_end_date else None,
            "accrued_amount": row.accrued_amount,
            "fixing_date": row.fixing_date.isoformat() if row.fixing_date else None,
            "fixing_value": row.fixing_value,
            "notional": row.notional,
        } for row in group.cashflows],
    }


def rate_helper_cashflow_group_from_dict(data: Mapping) -> RateHelperCashflowGroup:
    """Restore a validated immutable helper ledger from worker data."""
    return RateHelperCashflowGroup(
        data["curve_id"], data["helper_type"], data["base_currency"],
        tuple(tuple(item) for item in data["fx_rates_to_base"]), data["quote_key"],
        date.fromisoformat(data["pillar_date"]),
        tuple(RateHelperCashflow(
            row["leg_no"], row["cashflow_no"], date.fromisoformat(row["pay_date"]),
            row["currency"], row["amount"], row["discount_factor"], row["flow_type"],
            row["coupon"], row["accrual"],
            date.fromisoformat(row["accrual_start_date"])
                if row["accrual_start_date"] else None,
            date.fromisoformat(row["accrual_end_date"])
                if row["accrual_end_date"] else None,
            row["accrued_amount"],
            date.fromisoformat(row["fixing_date"]) if row["fixing_date"] else None,
            row["fixing_value"], row["notional"],
        ) for row in data["cashflows"]),
    )


__all__ = [
    "RateHelperCashflow",
    "RateHelperCashflowGroup",
    "rate_helper_cashflows",
    "rate_helper_cashflow_group_to_dict",
    "rate_helper_cashflow_group_from_dict",
]
