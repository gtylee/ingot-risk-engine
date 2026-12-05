from datetime import date

import numpy as np
import QuantLib as ql
import pytest

from ingot.conventions.indices import make_index
from ingot.products.capfloor import (CapFloorContract, SuppliedCapFloorMarketRoles,
    bachelier_optionlet_unit_value, capfloor_forward_from_bonds, price_capfloor)


ROLES = SuppliedCapFloorMarketRoles("discount:GBP-CSA", "projection:GBP-LIBOR-6M",
    "surface:GBP-normal", "strip:GBP-SONIA", "synthetic-alternate-currency")


def test_bachelier_vector_values_match_quantlib_analytic_formula():
    forward = np.array([.015, .025, .035])
    strike, stddev = .025, .01
    for is_call in (True, False):
        values = bachelier_optionlet_unit_value(forward, strike, stddev, is_call)
        option = ql.Option.Call if is_call else ql.Option.Put
        expected = [ql.bachelierBlackFormula(option, strike, value, stddev)
                    for value in forward]
        np.testing.assert_allclose(values, expected, rtol=1e-14, atol=1e-15)


def test_capfloor_forward_uses_distinct_curve_basis_and_convexity_terms():
    result = capfloor_forward_from_bonds(1.03, np.array([.97, .96]),
        np.array([.90, .88]), np.array([1.002, 1.004]), .5)
    expected = (1.03 * np.array([.97, .96]) / np.array([.90, .88])
                * np.array([1.002, 1.004]) - 1) / .5
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="positive basis and accrual"):
        capfloor_forward_from_bonds(0.0, 1.0, 1.0, 1.0, .5)


def test_gbp_capfloor_binds_explicit_index_calendar_and_distinct_curves():
    asof = date(2026, 2, 5)
    q_asof = ql.Date.from_date(asof)
    index = make_index("GBP-LIBOR-6M")
    contract = CapFloorContract(
        trade_id="synthetic-gbp", option_type="cap", position=1,
        start=date(2027, 3, 30), end=date(2029, 3, 30), notional=1_000_000,
        cap_strike=.03, floor_strike=None, currency="GBP", index_name="GBP-LIBOR-6M",
        tenor="6M", calendar=ql.TARGET(), index_calendar=index.fixingCalendar(),
        schedule_convention=ql.ModifiedFollowing, term_convention=ql.ModifiedFollowing,
        payment_convention=ql.ModifiedFollowing, schedule_rule=ql.DateGeneration.Forward,
        end_of_month=False, day_count=ql.Actual365Fixed(), fixing_days=index.fixingDays(),
        gearing=1.0, spread=0.0)
    discount = ql.YieldTermStructureHandle(ql.FlatForward(q_asof, .01, ql.Actual365Fixed()))
    projection = ql.YieldTermStructureHandle(ql.FlatForward(q_asof, .035, ql.Actual365Fixed()))
    volatility = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
        q_asof, ql.UnitedKingdom(ql.UnitedKingdom.Exchange), ql.Following,
        .01, ql.Actual365Fixed(), ql.Normal))
    result = price_capfloor(contract, asof=asof, discount_curve=discount,
        forwarding_curve=projection, optionlet_volatility=volatility,
        historical_fixings={}, market_roles=ROLES)
    assert result.currency == "GBP"
    assert result.signed_npv > 0
    assert result.market_roles == ROLES


def test_capfloor_index_currency_mismatch_is_rejected():
    index = make_index("GBP-LIBOR-6M")
    contract = CapFloorContract(
        trade_id="bad", option_type="cap", position=1,
        start=date(2027, 3, 30), end=date(2028, 3, 30), notional=1_000_000,
        cap_strike=.03, floor_strike=None, currency="EUR", index_name="GBP-LIBOR-6M",
        tenor="6M", calendar=ql.TARGET(), index_calendar=index.fixingCalendar(),
        schedule_convention=ql.ModifiedFollowing, term_convention=ql.ModifiedFollowing,
        payment_convention=ql.ModifiedFollowing, schedule_rule=ql.DateGeneration.Forward,
        end_of_month=False, day_count=ql.Actual365Fixed(), fixing_days=index.fixingDays(),
        gearing=1.0, spread=0.0)
    q_asof = ql.Date(5, 2, 2026)
    discount = ql.YieldTermStructureHandle(ql.FlatForward(q_asof, .01, ql.Actual365Fixed()))
    vol = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
        q_asof, ql.TARGET(), ql.Following, .01, ql.Actual365Fixed(), ql.Normal))
    with pytest.raises(ValueError, match="currency, index, tenor"):
        price_capfloor(contract, asof=date(2026, 2, 5), discount_curve=discount,
            forwarding_curve=discount, optionlet_volatility=vol,
            historical_fixings={}, market_roles=ROLES)


def test_boolean_position_is_rejected():
    index = make_index("GBP-LIBOR-6M")
    with pytest.raises(ValueError, match="position must be long or short"):
        CapFloorContract(
            trade_id="bad", option_type="cap", position=True,
            start=date(2027, 3, 30), end=date(2028, 3, 30), notional=1_000_000,
            cap_strike=.03, floor_strike=None, currency="GBP", index_name="GBP-LIBOR-6M",
            tenor="6M", calendar=ql.TARGET(), index_calendar=index.fixingCalendar(),
            schedule_convention=ql.ModifiedFollowing, term_convention=ql.ModifiedFollowing,
            payment_convention=ql.ModifiedFollowing, schedule_rule=ql.DateGeneration.Forward,
            end_of_month=False, day_count=ql.Actual365Fixed(), fixing_days=index.fixingDays(),
            gearing=1.0, spread=0.0)
