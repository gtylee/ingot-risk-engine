from datetime import date
from types import SimpleNamespace

import pytest
import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.products.normal_option import bachelier_unit_value
from ingot.capfloor import (
    CapFloorCalibrationSpec,
    CapFloorMarket,
    CapFloorContract,
    CapFloorOptionlet,
    NormalOptionletSurface,
    _LinearOptionletAdapter,
    price_capfloor,
    strip_normal_optionlets,
)


def test_normal_option_rate_matches_intrinsic_at_zero_volatility():
    assert bachelier_unit_value(0.03, 0.02, 0.0, True) == pytest.approx(0.01)
    assert bachelier_unit_value(0.01, 0.02, 0.0, True) == pytest.approx(0.0)
    assert bachelier_unit_value(0.01, 0.02, 0.0, False) == pytest.approx(0.01)


def test_normal_option_rate_is_symmetric_at_the_money():
    call = bachelier_unit_value(0.02, 0.02, 0.01, True)
    floor = bachelier_unit_value(0.02, 0.02, 0.01, False)
    assert call == pytest.approx(floor)
    assert call > 0.0



def test_common_normal_rate_kernel_preserves_deep_otm_optionlet_value():
    # The former capfloor-local helper used 1-CDF, returning a negative
    # premium for this eight-sigma out-of-the-money floorlet.
    expected = 7.55026241194e-20
    assert bachelier_unit_value(-.012, -.02, .001, False) == pytest.approx(
        expected, rel=1e-10, abs=0.)
    assert bachelier_unit_value(-.028, -.02, .001, True) == pytest.approx(
        expected, rel=1e-10, abs=0.)


def test_optionlet_surface_rejects_expiry_or_strike_extrapolation():
    class Adapter:
        def volatility(self, fixing_date, strike):
            return 0.01

    surface = NormalOptionletSurface(
        "EUR-EURIBOR-6M",
        (date(2027, 1, 1), date(2027, 7, 1), date(2028, 1, 1)),
        (0.0, 0.5, 1.0),
        ((0.01, 0.02, 0.03),) * 3,
        ((0.01, 0.01, 0.01),) * 3,
        (("q1", "q2", "q3"),) * 3,
        (date(2027, 1, 1),),
        (((0.01, "q1"), (0.02, "q2"), (0.03, "q3")),),
        "test quotes",
        Adapter(),
    )
    assert surface.volatility(date(2027, 4, 1), 0.02) == pytest.approx(0.01)
    with pytest.raises(UnsupportedInputError, match="outside calibrated optionlet dates"):
        surface.volatility(date(2026, 12, 31), 0.02)
    with pytest.raises(UnsupportedInputError, match="outside calibrated optionlet range"):
        surface.volatility(date(2027, 1, 1), 0.031)


def test_native_linear_optionlet_adapter_exact_knots_and_between_knots():
    asof = ql.Date(5, ql.February, 2016)
    first, last = ql.Date(5, ql.August, 2016), ql.Date(5, ql.August, 2017)
    adapter = _LinearOptionletAdapter(asof, ql.Actual365Fixed(), (first, last),
                                      (0.01, 0.02), ((0.01, 0.02), (0.03, 0.04)))
    assert adapter.volatility(first, 0.01) == pytest.approx(0.01)
    assert adapter.volatility(last, 0.02) == pytest.approx(0.04)
    midway = ql.Date(5, ql.February, 2017)
    time_weight = (ql.Actual365Fixed().yearFraction(first, midway)
                   / ql.Actual365Fixed().yearFraction(first, last))
    expected = (0.01 + 0.02 * time_weight) + 0.005
    assert adapter.volatility(midway, 0.015) == pytest.approx(expected, abs=1e-14)


def test_capfloor_contract_requires_optionlet_rows():
    with pytest.raises(ValueError, match="at least one"):
        CapFloorContract("cap", "EUR", "EUR-EURIBOR-6M", "cap", 1.0, (), "A360", "A360", "6M")


def test_capfloor_optionlet_requires_distinct_positive_accruals():
    with pytest.raises(ValueError, match="index_accrual"):
        CapFloorOptionlet(
            date(2027, 1, 1), date(2027, 7, 1), date(2027, 1, 1), date(2027, 7, 1),
            0.0, 0.5, 1_000_000, 0.02,
        )


def test_price_capfloor_uses_distinct_accruals_and_returns_local_and_base_values():
    asof = date(2026, 12, 4)
    fixing = date(2027, 6, 2)
    pay = date(2027, 12, 2)
    qlasof = ql.Date(asof.day, asof.month, asof.year)
    curve = ql.FlatForward(qlasof, 0.02, ql.Actual365Fixed())

    class Adapter:
        def volatility(self, fixing_date, strike):
            return 0.01

    fixing_dates = (date(2027, 1, 1), fixing, date(2028, 1, 1))
    surface = NormalOptionletSurface(
        "EUR-EURIBOR-6M", fixing_dates, (0.08, 0.5, 1.08), ((0.01, 0.02, 0.03),) * 3,
        ((0.01, 0.01, 0.01),) * 3, (("vol-q1", "vol-q2", "vol-q3"),) * 3, (date(2027, 6, 4),),
        (((0.01, "vol-q1"), (0.03, "vol-q2")),), "vol-q1;vol-q2", Adapter(),
    )
    market = SimpleNamespace(
        asof=asof, discount_curves={"EUR": curve},
        forwarding_curves={"EUR-EURIBOR-6M": curve}, fx_spots_asof={("EUR", "USD"): 1.1}, fixings={},
    )
    contract = CapFloorContract(
        "cap", "EUR", "EUR-EURIBOR-6M", "cap", 1.0,
        (CapFloorOptionlet(fixing, pay, date(2027, 6, 2), date(2027, 12, 2),
                           0.5, 0.49, 1_000_000, 0.02, quote_ids=("schedule-q",)),),
        "A360", "A365F", "6M",
    )
    result = price_capfloor(SimpleNamespace(asof=asof, base_currency="USD"), contract,
                            market, CapFloorMarket({"EUR-EURIBOR-6M": surface}, {}))
    assert result.npv_base == pytest.approx(result.npv_local * 1.1)
    assert result.optionlets[0].volatility == pytest.approx(0.01)
    assert result.optionlets[0].quote_ids == ("schedule-q", "vol-q1", "vol-q2")
    flow = result.optionlets[0]
    assert (flow.optionlet_no, flow.position, flow.pay_date) == (1, 1.0, pay)
    assert (flow.coupon_start, flow.coupon_end) == (date(2027, 6, 2), date(2027, 12, 2))
    assert (flow.coupon_accrual, flow.index_accrual, flow.notional, flow.strike) == (0.49, 0.5, 1_000_000, 0.02)


def test_asof_fixing_requires_explicit_fixing_value():
    asof = date(2026, 12, 4)
    qlasof = ql.Date(asof.day, asof.month, asof.year)
    curve = ql.FlatForward(qlasof, 0.02, ql.Actual365Fixed())
    market = SimpleNamespace(asof=asof, discount_curves={"EUR": curve},
        forwarding_curves={"EUR-EURIBOR-6M": curve}, fx_spots_asof={}, fixings={})
    contract = CapFloorContract("cap", "EUR", "EUR-EURIBOR-6M", "cap", 1.0,
        (CapFloorOptionlet(asof, date(2027, 6, 4), asof, date(2027, 6, 4),
                           0.5, 0.5, 1_000_000, 0.02),), "A360", "A360", "6M")
    class Adapter:
        def volatility(self, fixing_date, strike):
            return 0.01
    surface = NormalOptionletSurface("EUR-EURIBOR-6M", (date(2027, 1, 1),), (1.0,),
        ((0.01, 0.03),), ((0.01, 0.01),), (("q1", "q2"),), (date(2027, 1, 1),),
        (((0.01, "q1"), (0.03, "q2")),), "q1;q2", Adapter())
    with pytest.raises(UnsupportedInputError, match="on or before valuation date"):
        price_capfloor(SimpleNamespace(asof=asof, base_currency="EUR"), contract, market,
                       CapFloorMarket({"EUR-EURIBOR-6M": surface}, {}))


def test_historical_fixing_is_market_sourced_and_explicit_value_is_checked():
    asof = date(2026, 12, 4)
    fixing = date(2026, 12, 3)
    curve = ql.FlatForward(ql.Date(asof.day, asof.month, asof.year), 0.02, ql.Actual365Fixed())
    market = SimpleNamespace(asof=asof, discount_curves={"EUR": curve},
        forwarding_curves={"EUR-EURIBOR-6M": curve}, fx_spots_asof={},
        fixings={("EUR-EURIBOR-6M", fixing): 0.025})
    contract = CapFloorContract("cap", "EUR", "EUR-EURIBOR-6M", "cap", 1.0,
        (CapFloorOptionlet(fixing, date(2027, 6, 4), date(2026, 12, 4), date(2027, 6, 4),
                           0.5, 0.5, 1_000_000, 0.02, fixing_value=0.025),),
        "A360", "A360", "6M")
    class Adapter:
        def volatility(self, fixing_date, strike):
            return 0.01
    surface = NormalOptionletSurface("EUR-EURIBOR-6M", (date(2027, 1, 1),), (1.0,),
        ((0.01, 0.03),), ((0.01, 0.01),), (("q1", "q2"),), (date(2027, 1, 1),),
        (((0.01, "q1"), (0.03, "q2")),), "q1;q2", Adapter())
    result = price_capfloor(SimpleNamespace(asof=asof, base_currency="EUR"), contract, market,
        CapFloorMarket({"EUR-EURIBOR-6M": surface}, {}))
    assert result.optionlets[0].fixing_value == 0.025
    mismatched = CapFloorContract("cap", "EUR", "EUR-EURIBOR-6M", "cap", 1.0,
        (CapFloorOptionlet(fixing, date(2027, 6, 4), date(2026, 12, 4), date(2027, 6, 4),
                           0.5, 0.5, 1_000_000, 0.02, fixing_value=0.024),),
        "A360", "A360", "6M")
    with pytest.raises(ValueError, match="disagrees with built-market fixing"):
        price_capfloor(SimpleNamespace(asof=asof, base_currency="EUR"), mismatched, market,
            CapFloorMarket({"EUR-EURIBOR-6M": surface}, {}))


def test_capfloor_pricing_scopes_quantlib_evaluation_date_to_asof():
    asof = date(2016, 2, 5)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    ql.Settings.instance().evaluationDate = ql.Date(4, 12, 2026)
    curve = ql.FlatForward(ql_asof, 0.01, ql.Actual365Fixed())
    curve.enableExtrapolation()
    quotes = {
        f"CAPFLOOR/RATE_NVOL/EUR/{expiry}/6M/0/0/{strike}": vol
        for expiry in ("1Y", "2Y", "3Y")
        for strike, vol in ((0.01, 0.01), (0.02, 0.012), (0.03, 0.016))
    }
    snapshot = SimpleNamespace(asof=asof, quote_values=quotes)
    market = SimpleNamespace(asof=asof, discount_curves={"EUR": curve},
        forwarding_curves={"EUR-EURIBOR-6M": curve}, fx_spots_asof={}, fixings={})
    capfloor_market = strip_normal_optionlets(snapshot, market,
        CapFloorCalibrationSpec("EUR-EURIBOR-6M", "EUR_CF_N", "6M", "TARGET", "Following", "A365F"))
    surface = capfloor_market.surface("EUR-EURIBOR-6M")
    fixing = surface.fixing_dates[1]
    strike = surface.strikes[1][1]
    start = fixing
    end_ql = ql.TARGET().advance(ql.Date(fixing.day, fixing.month, fixing.year), ql.Period(6, ql.Months))
    end = date(end_ql.year(), end_ql.month(), end_ql.dayOfMonth())
    pay = end
    contract = CapFloorContract("cap", "EUR", "EUR-EURIBOR-6M", "cap", 1.0,
        (CapFloorOptionlet(fixing, pay, start, end, 0.5, 0.5, 1_000_000, strike),),
        "A360", "A360", "6M")
    previous = ql.Settings.instance().evaluationDate
    result = price_capfloor(SimpleNamespace(asof=asof, base_currency="EUR"), contract,
        market, capfloor_market)
    assert result.optionlets[0].volatility >= 0.0
    assert ql.Settings.instance().evaluationDate == previous


def test_optionlet_stripping_resolves_non_eur_index_currency_and_factory():
    asof = date(2016, 2, 5)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    curve = ql.FlatForward(ql_asof, 0.02, ql.Actual365Fixed())
    curve.enableExtrapolation()
    quotes = {
        f"CAPFLOOR/RATE_NVOL/GBP/{expiry}/3M/0/0/{strike}": vol
        for expiry in ("1Y", "2Y", "3Y")
        for strike, vol in ((0.01, 0.01), (0.02, 0.012), (0.03, 0.016))
    }
    snapshot = SimpleNamespace(asof=asof, quote_values=quotes)
    market = SimpleNamespace(
        asof=asof, discount_curves={"GBP": curve},
        forwarding_curves={"GBP-LIBOR-3M": curve}, fx_spots_asof={}, fixings={},
    )
    spec = CapFloorCalibrationSpec(
        "GBP-LIBOR-3M", "GBP_CF_N", "3M", "UK", "Following", "A365F",
    )
    surface = strip_normal_optionlets(snapshot, market, spec).surface("GBP-LIBOR-3M")
    assert surface.fixing_dates
    assert surface.index == "GBP-LIBOR-3M"


def test_explicit_exclude_settled_preserves_original_coupon_number_and_history_policy():
    asof = date(2026, 12, 4)
    fixing = date(2026, 12, 3)
    curve = ql.FlatForward(ql.Date.from_date(asof), .02, ql.Actual365Fixed())
    market = SimpleNamespace(asof=asof, discount_curves={"EUR": curve},
        forwarding_curves={"EUR-EURIBOR-6M": curve}, fx_spots_asof={},
        fixings={("EUR-EURIBOR-6M", fixing): .025})
    contract = CapFloorContract("cap", "EUR", "EUR-EURIBOR-6M", "cap", 1.0, (
        CapFloorOptionlet(date(2026, 6, 2), asof, date(2026, 6, 4), asof,
                           .5, .5, 1e6, .02),
        CapFloorOptionlet(fixing, date(2027, 6, 4), asof, date(2027, 6, 4),
                           .5, .5, 1e6, .02)), "A360", "A360", "6M")
    class Adapter:
        def volatility(self, fixing_date, strike):
            return .01
    surface = NormalOptionletSurface("EUR-EURIBOR-6M", (date(2027, 1, 1),), (1.,),
        ((.01, .03),), ((.01, .01),), (("q1", "q2"),), (date(2027, 1, 1),),
        (((.01, "q1"), (.03, "q2")),), "q1;q2", Adapter())
    ctx = SimpleNamespace(asof=asof, base_currency="EUR")
    vol = CapFloorMarket({"EUR-EURIBOR-6M":surface}, {})
    with pytest.raises(UnsupportedInputError, match="missing fixing"):
        price_capfloor(ctx, contract, market, vol)
    value = price_capfloor(ctx, contract, market, vol, exclude_settled=True)
    assert len(value.optionlets) == 1 and value.optionlets[0].optionlet_no == 2
    assert value.optionlets[0].amount == pytest.approx(2500.)
