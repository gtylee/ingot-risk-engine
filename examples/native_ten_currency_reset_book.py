"""Two different AUD/NZD reset notionals using the same FX fixing definition.

Synthetic, zero-lag FX resets are deliberately explicit. The example is
also used by the derivative acceptance tests, and is not engine logic.
"""
from datetime import date
from hashlib import sha256

import QuantLib as ql

from ingot.native_ccs_scenarios import NativeCcsComposition
from ingot.products.ccs import (
    CCSContract, CCSContractBook, CCSCoupon, CCSPrincipalEvent, ResetNotional,
)


def make_resettable_ccs_composition(
    request,
    *,
    start=date(2024, 6, 3),
    mid=date(2024, 7, 3),
    end=date(2024, 8, 5),
    counterparty="cp",
    netting_set="net",
):
    """Build two explicit foreign/foreign CCS contracts on a typed market."""
    foreign_currency, reset_currency = "AUD", "NZD"
    fx_index = "FX-TEST-AUD-NZD"
    contracts = []
    fx_dates = {}

    for number, foreign_amount in enumerate((700_000., 1_100_000.)):
        trade_id = f"reset-{number}"
        coupons = []
        principal = []

        for period, (accrual_start, accrual_end) in enumerate(
            ((start, mid), (mid, end)), start=1,
        ):
            index = request.market.index_conventions.make("AUD-BBSW-3M")
            fixing = index.fixingDate(ql.Date.from_date(accrual_start)).to_date()
            reset = ResetNotional(
                foreign_currency=foreign_currency, foreign_amount=foreign_amount,
                source_fx_index=fx_index, resolved_fx_index=fx_index,
                fixing_date=accrual_start, domestic_currency=reset_currency,
                fx_base_currency=foreign_currency, fx_quote_currency=reset_currency,
            )
            fx_dates[(reset.source_fx_index, accrual_start)] = accrual_start
            common = dict(
                trade_id=trade_id, number=period, accrual_start=accrual_start,
                accrual_end=accrual_end, payment_date=accrual_end,
                accrual=(accrual_end-accrual_start).days/365,
                cashflow_spec=None,
            )
            coupons.extend((
                CCSCoupon(
                    leg_no=1, currency=foreign_currency, payer=True,
                    fixed_rate=None, index="AUD-BBSW-3M", spread=.001,
                    fixing_date=fixing, fixed_notional=foreign_amount,
                    reset_notional=None, **common,
                ),
                CCSCoupon(
                    leg_no=2, currency=reset_currency, payer=False,
                    fixed_rate=.032, index=None, spread=0., fixing_date=None,
                    fixed_notional=None, reset_notional=reset, **common,
                ),
            ))

            # Reset currency pays the reset-adjusted start principal
            # and receives the end principal for each separate period.
            for label, payment, direction in (
                ("start", accrual_start, -1), ("end", accrual_end, 1),
            ):
                principal.append(CCSPrincipalEvent(
                    trade_id=trade_id, leg_no=2,
                    event_id=f"{trade_id}:{period}:{label}", kind=label,
                    payment_date=payment, currency=reset_currency, payer=False,
                    leg_direction=direction, fixed_notional=None, reset_notional=reset,
                ))

        # Foreign currency exchanges the original fixed principal only at
        # the contract boundaries.
        for label, payment, direction in (("start", start, -1), ("end", end, 1)):
            principal.append(CCSPrincipalEvent(
                trade_id=trade_id, leg_no=1, event_id=f"{trade_id}:a-{label}",
                kind=label, payment_date=payment, currency=foreign_currency,
                payer=True, leg_direction=direction,
                fixed_notional=foreign_amount, reset_notional=None,
            ))

        contracts.append(CCSContract(
            trade_id=trade_id, counterparty=counterparty, netting_set=netting_set,
            coupons=tuple(coupons), principal_events=tuple(principal),
            currencies=(foreign_currency, reset_currency),
        ))

    book = CCSContractBook(
        contracts=tuple(contracts),
        source_sha256=sha256(repr(contracts).encode()).hexdigest(),
        fx_convention_sha256="b"*64,
    )
    return NativeCcsComposition(
        request=request, book=book, fx_value_dates=fx_dates, observed_fx_fixings={},
    )
