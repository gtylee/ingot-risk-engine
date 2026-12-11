from dataclasses import replace
from datetime import date

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars
from ingot.market_types import BuiltMarket
from ingot.sensitivity.par_conversion import ParConversionError
from ingot.sensitivity.par_instruments import RateParInstrument, par_rate_and_pillar
from ingot.risk_factors import RiskFactorKey


ASOF = ql.Date(5, 2, 2016)
KEY = RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-6M", {"tenor": "1Y"})


def _curve(rate):
    return ql.FlatForward(ASOF, rate, ql.Actual365Fixed())


def test_fra_tenor_is_end_of_accrual_and_pillar_is_adjusted_maturity():
    projection = _curve(.03)
    index = ql.Euribor6M(ql.YieldTermStructureHandle(projection))
    spec = RateParInstrument(KEY, "1Y", "FRA", "EUR-6M-FRA-CONVENTIONS", "EUR",
                             "EUR-EURIBOR-6M", False)
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = ASOF
        quote, pillar = par_rate_and_pillar(spec, ASOF, _curve(.02), projection,
                                            at_par=True)
        calendar = index.fixingCalendar()
        adjusted_asof = calendar.adjust(ASOF)
        spot = index.valueDate(adjusted_asof)
        start = calendar.advance(spot, ql.Period("6M"),
                                 index.businessDayConvention(), index.endOfMonth())
        assert quote == pytest.approx(index.fixing(index.fixingDate(start)), abs=1e-12)
        assert pillar == index.maturityDate(start)
        assert pillar > ASOF + ql.Period("1Y")
    finally:
        settings.evaluationDate = previous


def test_named_discount_index_binding_is_used_for_index_par_helper():
    discount, named_discount, forward = _curve(.01), _curve(.045), _curve(.03)
    market = BuiltMarket(date(2016, 2, 5), "EUR", {"EUR": discount},
                         {"EUR-EURIBOR-6M": forward}, {}, {}, {})
    spec = RateParInstrument(KEY, "1Y", "IRS", "EUR-6M-SWAP-CONVENTIONS", "EUR",
                             "EUR-EURIBOR-6M", False, ql.TARGET(), ql.Period("6M"),
                             ql.ModifiedFollowing, ql.Thirty360(ql.Thirty360.BondBasis),
                             discount_curve_name="EUR-EONIA")
    named, _ = par_quotes_and_pillars((spec,), market, at_par=True,
                                      discount_index_curves={"EUR-EONIA": named_discount})
    ordinary, _ = par_quotes_and_pillars((replace(spec, discount_curve_name=None),),
                                         market, at_par=True)
    assert named[KEY] != pytest.approx(ordinary[KEY], abs=1e-7)
    with pytest.raises(ValueError, match="discount index EUR-EONIA is unresolved"):
        par_quotes_and_pillars((spec,), market, at_par=True)
