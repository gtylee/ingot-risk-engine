from datetime import date
from math import isfinite

import QuantLib as ql
import pytest

from ingot.products.fx_black import (
    FxBlackExpiry,
    FxBlackTargetSpec,
    build_fx_black_targets,
)


def test_fx_black_targets_resolve_currency_orientation_and_independent_prices():
    asof = date(2025, 1, 2)
    anchor = ql.Date(2, 1, 2025)
    domestic = ql.FlatForward(anchor, .035, ql.Actual365Fixed())
    foreign = ql.FlatForward(anchor, .012, ql.Actual360())
    domestic.enableExtrapolation()
    foreign.enableExtrapolation()
    market = build_fx_black_targets(FxBlackTargetSpec(
        asof, "CHF", "USD", .91, .16, date(2026, 1, 2),
        ql.TARGET(), ql.Actual365Fixed(),
        (FxBlackExpiry("1Y", date(2026, 1, 2)),
         FxBlackExpiry("3Y", date(2028, 1, 2))),
        domestic, foreign, use_domestic_time_for_foreign_curve=True,
    ))
    assert (market.foreign_currency, market.domestic_currency) == ("CHF", "USD")
    assert len(market.targets) == 2
    assert all(isfinite(target.target_price) and target.target_price >= 0
               for target in market.targets)
    assert all(abs(target.price_residual) <= 1e-12 for target in market.targets)
    first = market.targets[0]
    expiry = ql.Date(2, 1, 2026)
    expected_date_forward = .91 * foreign.discount(expiry) / domestic.discount(expiry)
    assert first.date_forward == pytest.approx(expected_date_forward, abs=1e-14)


def test_fx_black_rejects_missing_or_same_currency_market_inputs():
    asof = date(2025, 1, 2)
    anchor = ql.Date(2, 1, 2025)
    curve = ql.FlatForward(anchor, .02, ql.Actual365Fixed())
    with pytest.raises(ValueError, match="must differ"):
        FxBlackTargetSpec(
            asof, "USD", "USD", 1.0, .1, date(2026, 1, 2),
            ql.TARGET(), ql.Actual365Fixed(), (FxBlackExpiry("1Y", date(2026, 1, 2)),),
            curve, curve,
        )
