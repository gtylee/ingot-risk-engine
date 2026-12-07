from datetime import date

import QuantLib as ql
import pytest

from ingot.market_builders.bma_ratio_curve import BmaRatioQuote, bootstrap_bma_ratio_curve


def _build(*, asof, discount, projection, index):
    return bootstrap_bma_ratio_curve(
        asof,
        (
            BmaRatioQuote(
                "BMA_SWAP/RATIO/USD/3M/1Y",
                ql.Period(3, ql.Months),
                ql.Period(1, ql.Years),
                0.8,
            ),
        ),
        discount_curve=discount,
        projection_curve=projection,
        index=index,
        # A four-business-day start keeps this one-row synthetic regression
        # independent of process-wide historical fixing state.
        bma_settlement_days=4,
        index_settlement_days=2,
        index_payment_period=ql.Period(3, ql.Months),
        bma_schedule_convention=ql.ModifiedFollowing,
    )


def test_bma_ratio_bootstrap_rebinds_index_to_selected_projection_curve():
    asof = ql.Date(5, 2, 2016)
    old_asof = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = asof
    try:
        day_count = ql.Actual365Fixed()
        discount = ql.FlatForward(asof, 0.01, day_count)
        selected_projection = ql.FlatForward(asof, 0.02, day_count)
        alternate_projection = ql.FlatForward(asof, 0.06, day_count)

        selected_index = ql.USDLibor(
            ql.Period(3, ql.Months), ql.YieldTermStructureHandle(selected_projection)
        )
        wrongly_linked_index = ql.USDLibor(
            ql.Period(3, ql.Months), ql.YieldTermStructureHandle(alternate_projection)
        )
        selected_curve, selected_rows = _build(
            asof=asof,
            discount=discount,
            projection=selected_projection,
            index=selected_index,
        )
        rebound_curve, rebound_rows = _build(
            asof=asof,
            discount=discount,
            projection=selected_projection,
            index=wrongly_linked_index,
        )
        alternate_curve, _ = _build(
            asof=asof,
            discount=discount,
            projection=alternate_projection,
            index=ql.USDLibor(
                ql.Period(3, ql.Months), ql.YieldTermStructureHandle(alternate_projection)
            ),
        )

        assert selected_rows[0].residual == pytest.approx(0.0, abs=1e-12)
        assert rebound_rows[0].residual == pytest.approx(0.0, abs=1e-12)
        assert tuple(selected_curve.dates()) == tuple(rebound_curve.dates())
        assert tuple(selected_curve.discounts()) == pytest.approx(
            tuple(rebound_curve.discounts()), abs=1e-14
        )
        assert abs(selected_curve.discounts()[-1] - alternate_curve.discounts()[-1]) > 1e-3
    finally:
        ql.Settings.instance().evaluationDate = old_asof
