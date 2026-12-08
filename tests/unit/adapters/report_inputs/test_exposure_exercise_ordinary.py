"""Independent contractual report conventions for source exercise pricing."""
from datetime import date
from types import SimpleNamespace
import csv
from io import StringIO

import pytest
import QuantLib as ql

from ingot.adapters.report_inputs.exposure_exercise_cashflows import exercise_premium_row
from ingot.adapters.report_inputs.exposure_exercise_ordinary_publication import render_rates_fx_parameters
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams


@pytest.mark.parametrize("signed_amount", [-1000., 1000.])
def test_native_premium_report_sign_separate_from_economic_payment(signed_amount):
    asof = date(2031, 1, 1)
    pay = date(2032, 1, 1)
    discount = ql.FlatForward(ql.Date.from_date(asof), .05, ql.Actual365Fixed())
    row, = exercise_premium_row(trade_id="arbitrary", trade_type="Swaption",
        pay_date=pay, signed_amount=signed_amount, currency="GBP", base_currency="GBP",
        discount=discount, asof=asof)
    # Source Swaption::build's tradeMultiplier enum ternary produces this
    # native reporting sign; it must never mutate the economic contract.
    assert row.amount == -signed_amount
    assert row.present_value == pytest.approx(-signed_amount * discount.discount(ql.Date.from_date(pay)))
    assert row.currency == "GBP"
    assert exercise_premium_row(trade_id="arbitrary", trade_type="Swaption",
        pay_date=asof, signed_amount=signed_amount, currency="GBP", base_currency="GBP",
        discount=discount, asof=asof) == ()


def test_marginal_model_parameter_report_contains_actual_non_eur_values():
    spec = SimpleNamespace(
        rate_params=(("GBP", LGMParams((1.5,),(.012,.024),(),(.035,),-.1,1.1)),),
        fx_factors=(FxLgmFactor("CAD","GBP",(2.,),(.10,.13)),))
    rows = {(row["#Factor"], row["Parameter"], float(row["StartTime"])): float(row["Value"])
            for row in csv.DictReader(StringIO(render_rates_fx_parameters(spec)))}
    assert rows == {
        ("IR:GBP","alpha",0.):.012, ("IR:GBP","alpha",1.5):.024,
        ("IR:GBP","kappa",0.):.035, ("IR:GBP","shift",0.):-.1,
        ("IR:GBP","scaling",0.):1.1, ("FX:CADGBP","sigma",0.):.1,
        ("FX:CADGBP","sigma",2.):.13,
    }
