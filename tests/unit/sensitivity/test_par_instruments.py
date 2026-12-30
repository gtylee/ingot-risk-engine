"""Generic par-helper dates, policy and non-EUR quote behaviour."""
import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.ore_par_instruments import par_controls
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument, par_rate_and_pillar
from ingot.sensitivity.types import UnsupportedSensitivityError


@pytest.mark.parametrize("parameters,expected", [
    ({}, (False, False)),
    ({"parSensitivity": "Y"}, (True, True)),
    ({"parSensitivity": "Y", "alignPillars": "N"}, (True, False)),
    ({"parSensitivity": "N", "alignPillars": "Y"}, (False, True)),
])
def test_native_alignment_defaults_and_explicit_controls(parameters, expected):
    assert par_controls(parameters) == expected


@pytest.mark.parametrize("token", ["maybe", "yes", "no", " Y "])
def test_invalid_par_controls_fail_closed(token):
    with pytest.raises(UnsupportedSensitivityError):
        par_controls({"parSensitivity": token})


def test_non_eur_par_deposit_uses_helper_tenor_not_index_tenor():
    asof = ql.Date(5, 2, 2016)
    source_curve = ql.FlatForward(asof, 0.025, ql.Actual365Fixed())
    key = RiskFactorKey("INDEX_CURVE", "GBP-LIBOR-6M", {"tenor": "2W"})
    spec = RateParInstrument(key, "2W", "DEP", "term-deposit", "GBP",
                             "GBP-LIBOR-6M", False)
    index = ql.GBPLibor(ql.Period("6M"))
    cal = index.fixingCalendar()
    start = cal.advance(asof, index.fixingDays(), ql.Days)
    end = cal.advance(start, ql.Period("2W"), index.businessDayConvention(), index.endOfMonth())
    expected = (source_curve.discount(start) / source_curve.discount(end) - 1) / (
        index.dayCounter().yearFraction(start, end))
    quote, pillar = par_rate_and_pillar(spec, asof, source_curve, source_curve, at_par=True)
    assert quote == pytest.approx(expected, abs=1e-14)
    assert pillar == end != index.maturityDate(start)


def test_par_helper_removes_and_restores_todays_fixing():
    settings = ql.Settings.instance()
    old_date, old_enforce = settings.evaluationDate, settings.enforcesTodaysHistoricFixings
    asof = ql.Date(5, 2, 2016)
    settings.evaluationDate = asof
    index = ql.Euribor6M()
    history = index.timeSeries()
    old_dates, old_values = list(history.dates()), list(history.values())
    try:
        curve = ql.FlatForward(asof, 0.02, ql.Actual365Fixed())
        key = RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-6M", {"tenor": "2Y"})
        spec = RateParInstrument(key, "2Y", "IRS", "term-swap", "EUR",
                                 "EUR-EURIBOR-6M", False,
                                 ql.TARGET(), ql.Period("1Y"), ql.ModifiedFollowing,
                                 ql.Thirty360(ql.Thirty360.USA))
        index.clearFixings()
        quote, pillar = par_rate_and_pillar(spec, asof, curve, curve, at_par=True)
        index.addFixing(asof, 0.25)
        settings.enforcesTodaysHistoricFixings = True
        bumped, bumped_pillar = par_rate_and_pillar(spec, asof, curve, curve, at_par=True)
        assert bumped == pytest.approx(quote, abs=1e-14)
        assert bumped_pillar == pillar
        assert index.pastFixing(asof) == 0.25
        assert settings.enforcesTodaysHistoricFixings is True
    finally:
        index.clearFixings()
        if old_dates:
            index.addFixings(old_dates, old_values, True)
        settings.evaluationDate = old_date
        settings.enforcesTodaysHistoricFixings = old_enforce
