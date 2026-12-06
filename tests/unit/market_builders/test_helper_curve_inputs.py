import pytest
import QuantLib as ql

from ingot.market_builders.helper_curve import bootstrap_helper_curve


def _deposit_helper(asof):
    return ql.DepositRateHelper(
        0.025, ql.Period(6, ql.Months), 2, ql.TARGET(), ql.ModifiedFollowing,
        False, ql.Actual360())


def test_helper_curve_uses_explicit_asof_day_counter_and_extrapolation():
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    asof = ql.Date(2, ql.January, 2020)
    try:
        settings.evaluationDate = asof
        helper = _deposit_helper(asof)
        curve, pillars = bootstrap_helper_curve(
            "resolved-test", (("deposit-6m", 0.025, helper, 1.0),),
            asof=asof, day_counter=ql.Actual360(), extrapolate=False)
        assert curve.referenceDate() == asof
        assert curve.dayCounter().name() == "Actual/360"
        assert len(pillars) == 1
        future = helper.latestDate() + ql.Period(1, ql.Years)
        with pytest.raises(RuntimeError):
            curve.discount(future)

        extrapolating, _ = bootstrap_helper_curve(
            "resolved-test-extrapolated", (("deposit-6m", 0.025, helper, 1.0),),
            asof=asof, day_counter=ql.Actual360(), extrapolate=True)
        assert extrapolating.referenceDate() == asof
        assert extrapolating.discount(future) > 0.0
    finally:
        settings.evaluationDate = previous


def test_helper_curve_rejects_missing_resolved_conventions():
    asof = ql.Date(2, ql.January, 2020)
    helper = _deposit_helper(asof)
    with pytest.raises(TypeError):
        bootstrap_helper_curve("resolved-test", (("deposit-6m", 0.025, helper, 1.0),))
