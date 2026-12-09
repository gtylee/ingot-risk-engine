"""Deterministic mortgage pass-through amortisation and discounted valuation.

Scheduled borrower principal is resolved first; prepayment is conditional
on the remaining balance. The resulting repayments are authenticated by
the shared PrincipalSchedule. No OAS, credit loss, stochastic prepayment,
or implicit refinancing-rate proxy is represented.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import exp, expm1, fsum, isfinite, log1p, ulp

import QuantLib as ql

from ingot.cashflows.amounts import discounted_cashflow_value, signed_coupon_amount
from ingot.cashflows.schedules import _calendar, _convention, _ql_date, _pydate
from ingot.domain.validation import _finite
from ingot.market.native_inputs import MarketInputs
from ingot.products.bond import _selected_curve, _discount_curve, _df
from ingot.products.mbs_terms import MbsPoolContract, MbsPeriodCashflow, MbsPrice
from ingot.products.principal_schedule import PrincipalRepayment, PrincipalSchedule, same_face


@dataclass(frozen=True, slots=True)
class _ProjectedPeriod:
    number: int
    start: date
    end: date
    payment: date
    scheduled: float
    prepaid: float
    balloon: float
    rounding: float
    probability: float


def _level_principal(balance: float, rate: float, remaining: int) -> float:
    """Principal slice of a level-payment mortgage with n periods remaining.

    B*r / ((1+r)^n - 1), with stable zero/near-zero and negative-rate
    limits. The final period retires the actual outstanding residual.
    """
    if remaining == 1:
        return balance
    if rate == 0.0:
        return balance / remaining
    exponent = remaining * log1p(rate)
    if exponent > 700.0:
        # Algebraically the same ratio, avoiding overflow for large positive
        # rates; non-representable amortisation fails explicitly below.
        decay = exp(-exponent)
        principal = balance * (rate * decay / (1.0 - decay))
    else:
        principal = balance * (rate / expm1(exponent))
    if not isfinite(principal) or not 0.0 < principal <= balance:
        raise ValueError("level-payment principal is not representable for supplied WAC and term")
    return principal


def _project(contract: MbsPoolContract) -> tuple[PrincipalSchedule, tuple[_ProjectedPeriod, ...]]:
    qstart = _ql_date(contract.balance_date)
    calendar = _calendar(contract.payment_calendar)
    convention = _convention(contract.payment_convention)
    current = contract.balance_date
    previous_payment = current
    initial = float(contract.outstanding_face)
    repayments: list[PrincipalRepayment] = []
    reductions: list[float] = []
    periods: list[_ProjectedPeriod] = []
    for number in range(1, contract.remaining_periods + 1):
        # Source of truth is initial face and prior reductions, as in the
        # shared ledger. Do not carry a rounded running balance or truncate
        # the pool when its monetary size falls below an arbitrary minimum.
        balance = fsum((initial, *reductions))
        if balance <= 0:
            break
        remaining = contract.remaining_periods - number + 1
        try:
            qend = ql.NullCalendar().advance(
                qstart, ql.Period(number * contract.period_months, ql.Months),
                ql.Unadjusted, contract.end_of_month)
            end = _pydate(qend)
            payment = _pydate(calendar.adjust(qend + contract.payment_delay_days, convention))
        except (RuntimeError, OverflowError) as exc:
            raise ValueError("MBS payment date exceeds supported calendar range") from exc
        if end <= current or payment < end or payment <= previous_payment:
            raise ValueError("MBS accrual/payment dates must advance; payment cannot precede accrual end")
        borrower_interest = signed_coupon_amount(balance, 1.0, contract.periodic_wac, False)
        if contract.contractual_payment is None:
            scheduled = _level_principal(balance, contract.periodic_wac, remaining)
        else:
            net = (0.0 if same_face(contract.contractual_payment, borrower_interest)
                   else contract.contractual_payment - borrower_interest)
            if net < 0.0:
                raise ValueError("contractual payment implies unsupported negative amortisation")
            scheduled = min(balance, net)
        probability = contract.prepayment.period_probability(
            contract.annual_wac, contract.age_months + (number - 1) * contract.period_months,
            contract.period_months)
        if not isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("prepayment rule must produce a bounded finite probability")
        unpaid = max(0.0, balance - scheduled)
        prepaid = min(unpaid, unpaid * probability)
        total = min(balance, fsum((scheduled, prepaid)))
        residual = balance - total
        balloon = rounding = 0.0
        # Round off only representation error, not small but genuine pool
        # balances. A contractual maturity shortfall needs stated permission.
        tolerance = 8.0 * ulp(initial)
        if residual <= tolerance:
            rounding = residual
            total = balance
        elif remaining == 1:
            if not contract.allow_final_balloon:
                raise ValueError("contractual payment does not retire principal at maturity")
            balloon = residual
            total = balance
        if total > 0.0:
            if total < balance and balance - total == balance:
                raise ValueError("principal payment is below representable pool face precision")
            repayments.append(PrincipalRepayment(end, payment, total))
            reductions.append(-total)
        periods.append(_ProjectedPeriod(number, current, end, payment, scheduled, prepaid,
                                         balloon, rounding, probability))
        current, previous_payment = end, payment
        if total == balance:
            break
    principal = PrincipalSchedule(initial, tuple(repayments))
    return principal, tuple(periods)


def price_mbs(contract: MbsPoolContract, market: MarketInputs, *,
              discount_spread: float = 0.0) -> MbsPrice:
    """Price projected pass-through payments on one explicitly selected curve.

    The optional spread is continuous discounting only; not OAS or a model
    of default risk. All periodic loan cashflows are projected deterministically.
    """
    if not isinstance(contract, MbsPoolContract) or not isinstance(market, MarketInputs):
        raise TypeError("resolved MbsPoolContract and MarketInputs are required")
    _finite(discount_spread, "discount spread")
    if contract.balance_date != market.asof:
        raise ValueError("market valuation date must equal the observed MBS balance date")
    source = _selected_curve(market, contract.discount_curve_id, contract.currency)
    discount = _discount_curve(source, discount_spread)
    principal, periods = _project(contract)
    repayments = {row.effective_date: row for row in principal.repayments}
    marks, pv, interest, wal = [], [], [], []
    for period in periods:
        opening = principal.coupon_balance(period.start)
        closing = principal.coupon_balance(period.end)
        repayment = repayments.get(period.end)
        principal_cash = repayment.cash_amount if repayment else 0.0
        borrower_interest = signed_coupon_amount(opening, 1.0, contract.periodic_wac, False)
        investor_interest = signed_coupon_amount(opening, 1.0, contract.periodic_pass_through_rate, False)
        servicing_interest = borrower_interest - investor_interest
        if not isfinite(servicing_interest):
            raise ValueError("MBS servicing interest must be finite")
        projected_payment = fsum((period.scheduled, period.prepaid, period.balloon, period.rounding))
        if not same_face(principal_cash, projected_payment):
            raise ValueError("projected principal components disagree with authenticated ledger")
        if closing == 0.0 and period.number != periods[-1].number:
            raise ValueError("cashflows cannot continue past complete principal retirement")
        df = _df(discount, period.payment)
        amount = fsum((principal_cash, investor_interest))
        value = discounted_cashflow_value(amount, df)
        pv.append(value)
        interest.append(investor_interest)
        # Calendar payment-date WAL on ACT/365F (including remittance delay).
        wal.append((principal_cash / principal.initial_balance) *
                   ((period.payment - market.asof).days / 365.0))
        marks.append(MbsPeriodCashflow(period.number, period.start, period.end, period.payment,
            opening, borrower_interest, fsum((borrower_interest, period.scheduled)),
            period.scheduled, period.prepaid, period.balloon, period.rounding, closing,
            period.probability, investor_interest, servicing_interest,
            principal_cash, df,
            contract.holdings * amount, contract.holdings * value))
    npv = fsum(pv)
    result = MbsPrice(contract.trade_id, contract.security_id, contract.currency, market.asof,
        periods[-1].payment, contract.holdings * npv,
        100.0 * (npv / principal.initial_balance),
        contract.holdings * fsum(row.cash_amount for row in principal.repayments),
        contract.holdings * fsum(interest), fsum(wal), source.source_identity,
        discount_spread, principal, tuple(marks), contract.prepayment)
    if (not all(isfinite(value) for value in (
            result.signed_npv, result.price_per100, result.signed_principal, result.signed_interest,
            result.weighted_average_life_years)) or any(
            not isfinite(row.signed_amount) or not isfinite(row.signed_npv) for row in marks)):
        raise ValueError("MBS projected values and holdings must be finite")
    return result


__all__ = ["MbsPoolContract", "MbsPeriodCashflow", "MbsPrice", "price_mbs"]
