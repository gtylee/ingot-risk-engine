from datetime import date
from math import exp, log

import QuantLib as ql

from ingot.conventions.ibor_fallback import (
    IborFallbackRecipe, ORE_DEFAULT_IBOR_FALLBACKS, ibor_fallback_discount,
)


def _flat(asof, rate):
    return ql.FlatForward(ql.Date.from_date(asof), rate, ql.Actual365Fixed())


def test_native_eonia_default_and_pre_switch_selection():
    recipe = ORE_DEFAULT_IBOR_FALLBACKS["EUR-EONIA"]
    assert (recipe.replacement_index, recipe.spread, recipe.switch_date) == (
        "EUR-ESTER", 0.00085, date(2022, 1, 1))
    asof = date(2021, 12, 31)
    original, replacement = _flat(asof, 0.01), _flat(asof, 0.02)
    maturity = date(2024, 12, 31)
    assert ibor_fallback_discount(recipe, asof, maturity, original, replacement) == (
        original.discount(ql.Date.from_date(maturity)))


def test_eonia_uses_reference_period_spread_on_ester_curve():
    recipe = ORE_DEFAULT_IBOR_FALLBACKS["EUR-EONIA"]
    asof = date(2022, 1, 3)
    replacement = _flat(asof, 0.02)
    original = _flat(asof, 0.01)
    maturity = date(2025, 1, 3)
    end = ql.Date.from_date(asof) + ql.Eonia().tenor()
    coupon_time = ql.Eonia().dayCounter().yearFraction(ql.Date.from_date(asof), end)
    curve_time = replacement.dayCounter().yearFraction(replacement.referenceDate(), end)
    t = replacement.dayCounter().yearFraction(
        replacement.referenceDate(), ql.Date.from_date(maturity))
    expected = replacement.discount(ql.Date.from_date(maturity)) * exp(
        -t * log(1.0 + coupon_time * recipe.spread) / curve_time)
    assert ibor_fallback_discount(recipe, asof, maturity, original, replacement) == expected
