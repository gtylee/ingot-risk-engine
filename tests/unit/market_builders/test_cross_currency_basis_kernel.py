import QuantLib as ql
import pytest

from ingot.market_builders.cross_currency_basis import (
    fair_cross_currency_basis_spread,
    solve_monotone_discount_pillar,
)


@pytest.mark.parametrize("flat_is_domestic", [False, True])
def test_fair_cross_currency_basis_spread_preserves_leg_and_conversion_formula(
    flat_is_domestic,
):
    asof = ql.Date(2, ql.January, 2025)
    start = ql.Date(6, ql.January, 2025)
    end = ql.Date(6, ql.July, 2025)
    settlement = ql.Date(8, ql.January, 2025)
    dc = ql.Actual365Fixed()
    flat = ql.FlatForward(asof, 0.035, dc, ql.Continuous)
    spread = ql.FlatForward(asof, 0.021, dc, ql.Continuous)
    flat.enableExtrapolation()
    spread.enableExtrapolation()
    flat_leg = [
        ql.SimpleCashFlow(-1_000_000.0, start),
        ql.FixedRateCoupon(end, 1_000_000.0, 0.02, dc, start, end),
        ql.SimpleCashFlow(1_000_000.0, end),
    ]
    spread_leg = [
        ql.SimpleCashFlow(-1_100_000.0, start),
        ql.FixedRateCoupon(end, 1_100_000.0, 0.01, dc, start, end),
        ql.SimpleCashFlow(1_100_000.0, end),
    ]
    spot, quote = 1.12, 0.004
    if flat_is_domestic:
        conversion = spot * flat.discount(settlement) / spread.discount(settlement)
        npv = (ql.CashFlows.npv(flat_leg, flat, False, asof, asof)
               - conversion * ql.CashFlows.npv(spread_leg, spread, False, asof, asof))
        payer_bps = -conversion * ql.CashFlows.bps(spread_leg, spread, False, asof, asof)
    else:
        conversion = spot * spread.discount(settlement) / flat.discount(settlement)
        npv = (-ql.CashFlows.npv(spread_leg, spread, False, asof, asof)
               + conversion * ql.CashFlows.npv(flat_leg, flat, False, asof, asof))
        payer_bps = -ql.CashFlows.bps(spread_leg, spread, False, asof, asof)
    expected = quote - npv / (payer_bps / 1e-4)
    assert fair_cross_currency_basis_spread(
        flat_leg=flat_leg, spread_leg=spread_leg, flat_discount=flat,
        spread_discount=spread, spot=spot, settlement_date=settlement,
        asof=asof, flat_is_domestic=flat_is_domestic, quote=quote,
    ) == expected


def test_discount_pillar_solver_requires_one_monotone_root():
    root, implied, residual = solve_monotone_discount_pillar(
        anchor_discount=0.8, quote=0.5,
        implied_quote=lambda discount: 1.0 - discount,
        quote_key="Q/5Y",
    )
    assert root == pytest.approx(0.5, abs=1e-12)
    assert implied == pytest.approx(0.5, abs=1e-12)
    assert residual == pytest.approx(0.0, abs=1e-12)


def test_discount_pillar_solver_rejects_unbracketed_quote():
    with pytest.raises(ArithmeticError, match="not economically bracketed"):
        solve_monotone_discount_pillar(
            anchor_discount=0.8, quote=0.5,
            implied_quote=lambda discount: 1.0,
            quote_key="Q/5Y",
        )
