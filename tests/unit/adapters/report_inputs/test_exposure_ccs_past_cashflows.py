"""The bounded includePastCashflows report does not alter swap valuation."""
from datetime import date
from types import SimpleNamespace

import pytest

from ingot.adapters.report_inputs.exposure_ccs_past_cashflows import asof_principal_report_rows
from ingot.errors import UnsupportedCcsPaymentControlError
from ingot.products.ccs import CCSPrincipalEvent


ASOF = date(2020, 2, 5)


def _request(*, events=(), coupons=(), ordinary=()):
    def fx(currency, base):
        assert (currency, base) == ("GBP", "EUR")
        return 1.25
    assembly = SimpleNamespace(
        asof=ASOF, report_request=SimpleNamespace(base_currency="EUR"),
        roles={"pricing": SimpleNamespace(local_to=fx)},
    )
    contract = SimpleNamespace(trade_id="T", coupons=coupons, principal_events=events)
    book = SimpleNamespace(
        cross_currency=SimpleNamespace(contracts=(contract,)),
        ordinary=SimpleNamespace(cashflows=ordinary) if ordinary else None,
    )
    return assembly, book


def _event(payment_date=ASOF):
    return CCSPrincipalEvent("T", 1, "E", "fixed", payment_date, "GBP", True, 1, 80.0, None)


def test_fixed_asof_principal_uses_selected_spot_and_does_not_emit_future_events():
    row, = asof_principal_report_rows(*_request(events=(_event(), _event(date(2020, 2, 6)))))
    assert (row.trade_id, row.payment_date, row.leg_no, row.cashflow_no) == ("T", ASOF, 3, 1)
    assert (row.amount, row.discount_factor, row.present_value, row.present_value_base) == (
        -80.0, 1.0, -80.0, -100.0,
    )
    assert row.fixing_date is None


@pytest.mark.parametrize("request_parts", [
    {"events": (_event(date(2020, 2, 4)),)},
    {"coupons": (SimpleNamespace(payment_date=ASOF),)},
    {"ordinary": (SimpleNamespace(pay_date=ASOF),)},
    {"events": (SimpleNamespace(leg_no=0, payment_date=ASOF, fixed_notional=None,
                                 reset_notional=object()),)},
])
def test_history_or_unverified_asof_flows_refuse_before_publication(request_parts):
    with pytest.raises(UnsupportedCcsPaymentControlError, match="fixed as-of principal only"):
        asof_principal_report_rows(*_request(**request_parts))
