from datetime import date

import QuantLib as ql
import pytest

from ingot.cashflows.ibor import compile_ibor_coupon, raw_fixing, signed_coupon_amount
from ingot.conventions.indices import (make_index, make_overnight_index,
                                       resolve_index, resolve_index_dates)
from ingot.domain import CashflowSpec


def qld(value):
    return ql.Date(value.day, value.month, value.year)


def pydate(value):
    return date(value.year(), value.month(), value.dayOfMonth())


def coupon(end=date(2025, 7, 7), *, payer=True, day_count="ACT/365F", spread=0.001):
    start = date(2025, 1, 6)
    index = ql.Euribor6M()
    fixing = pydate(index.fixingDate(qld(start)))
    maturity = pydate(index.maturityDate(index.valueDate(qld(fixing))))
    dc = ql.Actual365Fixed() if day_count == "ACT/365F" else ql.Actual360()
    accrual = dc.yearFraction(qld(start), qld(end))
    spec = CashflowSpec("S", 1, 1, end, start, end, accrual, 1_000_000,
                        payer, "EUR", index="EUR-EURIBOR-6M", spread=spread,
                        fixing_date=fixing, index_maturity_date=maturity)
    return compile_ibor_coupon(spec, coupon_day_count=day_count, index_tenor="6M")


def test_eur_and_gbp_index_conventions_match_quantlib_primitives():
    for name, native in (("EUR-EURIBOR-3M", ql.Euribor3M()),
                         ("EUR-EURIBOR-6M", ql.Euribor6M()),
                         ("GBP-LIBOR-3M", ql.GBPLibor(ql.Period("3M"))),
                         ("GBP-LIBOR-6M", ql.GBPLibor(ql.Period("6M")),),
                         ("USD-LIBOR-3M", ql.USDLibor(ql.Period("3M"))),
                         ("USD-LIBOR-6M", ql.USDLibor(ql.Period("6M")))):
        info = resolve_index(name)
        assert info.fixing_days == native.fixingDays()
        assert info.fixing_calendar == native.fixingCalendar().name()
        assert info.day_count == native.dayCounter().name()
        fixing = date(2025, 1, 2)
        dates = resolve_index_dates(name, fixing)
        value = native.valueDate(qld(fixing))
        maturity = native.maturityDate(value)
        assert (dates.value_date, dates.maturity_date) == (pydate(value), pydate(maturity))
        assert dates.index_accrual == pytest.approx(native.dayCounter().yearFraction(value, maturity))


@pytest.mark.parametrize("name,native", (
    ("CHF-LIBOR-3M", ql.CHFLibor(ql.Period("3M"))),
    ("CHF-LIBOR-6M", ql.CHFLibor(ql.Period("6M"))),
    ("JPY-LIBOR-6M", ql.JPYLibor(ql.Period("6M"))),
))
def test_chf_and_jpy_source_term_indices_match_quantlib_primitives(name, native):
    resolved=resolve_index(name)
    index=make_index(name)
    assert index.name()==native.name()
    assert resolved.currency==native.currency().code()
    assert resolved.fixing_days==native.fixingDays()
    assert resolved.fixing_calendar==native.fixingCalendar().name()
    assert resolved.day_count==native.dayCounter().name()


def test_shared_index_factory_keeps_overnight_and_term_conventions_separate():
    for name, currency, day_count in (("EUR-EONIA", "EUR", "Actual/360"),
                                      ("GBP-SONIA", "GBP", "Actual/365 (Fixed)"),
                                      ("USD-SOFR", "USD", "Actual/360"),
                                      ("USD-FEDFUNDS", "USD", "Actual/360")):
        convention = resolve_index(name)
        index = make_overnight_index(name)
        assert convention.overnight
        assert convention.currency == currency
        assert convention.fixing_calendar == index.fixingCalendar().name()
        assert convention.day_count == day_count
        assert index.currency().code() == currency
    assert make_index("EUR-EURIBOR", tenor="6M").name() == ql.Euribor6M().name()
    with pytest.raises(ValueError, match="tenor is required"):
        make_index("EUR-EURIBOR")
    with pytest.raises(ValueError, match="does not accept a tenor"):
        make_overnight_index("USD-SOFR", tenor="1D")


def test_tenor_mismatch_holiday_and_unsupported_index_fail_closed():
    with pytest.raises(ValueError, match="tenor mismatch"):
        resolve_index("EUR-EURIBOR-6M", tenor="3M")
    with pytest.raises(ValueError, match="valid .* fixing date"):
        resolve_index_dates("EUR-EURIBOR-6M", date(2025, 12, 25))
    with pytest.raises(ValueError, match="unsupported index"):
        resolve_index("CHF-NOT-A-REGISTERED-INDEX")


@pytest.mark.parametrize("end", [date(2025, 4, 7), date(2025, 10, 6)])
def test_short_and_long_stub_keep_index_maturity_separate_from_coupon_end(end):
    item = coupon(end)
    assert item.spec.accrual_end == end
    assert item.index_dates.maturity_date != end
    assert item.index_dates.convention.day_count == "Actual/360"
    assert item.coupon_day_count == "ACT/365F"
    assert item.coupon_accrual != item.index_dates.index_accrual


def test_exact_index_dated_forward_today_history_and_signed_amount():
    item = coupon()
    dates = item.index_dates
    factors = {dates.value_date: 0.99, dates.maturity_date: 0.97}
    queried = []

    def discount(value):
        queried.append(value)
        return factors[value]

    asof = dates.fixing_date
    with pytest.raises(ValueError, match="missing historical"):
        raw_fixing(item, asof, {}, discount)
    projected = raw_fixing(item, asof, {}, discount, today_policy="project")
    assert queried == [dates.value_date, dates.maturity_date]
    expected = (0.99 / 0.97 - 1) / dates.index_accrual
    assert projected == pytest.approx(expected)
    history = {item.fixing_key: 0.023}
    assert raw_fixing(item, asof, history, discount) == 0.023
    assert raw_fixing(item, date(2025, 1, 3), history, discount) == 0.023
    assert signed_coupon_amount(item, projected) == pytest.approx(
        -1_000_000 * item.coupon_accrual * (expected + 0.001))


def test_coupon_adapter_rejects_wrong_fixing_lag_maturity_and_accrual():
    from dataclasses import replace

    item = coupon()
    with pytest.raises(ValueError, match="fixing calendar and lag"):
        compile_ibor_coupon(replace(item.spec, fixing_date=date(2025, 1, 3)),
                            coupon_day_count="ACT/365F")
    with pytest.raises(ValueError, match="index maturity"):
        compile_ibor_coupon(replace(item.spec, index_maturity_date=date(2025, 8, 1)),
                            coupon_day_count="ACT/365F")
    with pytest.raises(ValueError, match="coupon day count"):
        compile_ibor_coupon(item.spec, coupon_day_count="ACT/360")


@pytest.mark.parametrize("alias,dc",[
    ("A365",ql.Actual365Fixed()),
    ("ACT/ACT",ql.ActualActual(ql.ActualActual.ISDA)),
])
def test_named_ibor_coupon_source_clock_alias(alias,dc):
    from dataclasses import replace
    original=coupon()
    start,end=original.spec.accrual_start,original.spec.accrual_end
    accrual=dc.yearFraction(qld(start),qld(end))
    item=compile_ibor_coupon(replace(original.spec,accrual=accrual),coupon_day_count=alias)
    assert item.coupon_accrual==pytest.approx(accrual,abs=1e-15)
    assert signed_coupon_amount(item,.04)==pytest.approx(-1e6*accrual*.041)
