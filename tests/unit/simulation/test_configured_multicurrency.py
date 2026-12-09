"""Actual configured cross-asset paths for 10 and 11 currencies, not a whitelist."""
from datetime import date
from math import exp

import numpy as np
import pytest
import QuantLib as ql

from ingot import (
    DatedCurve, MarketInputs, MarketConfiguration, ModelConfiguration, Portfolio,
    Swap, SwapLeg, FXForward, NativeScenarioConfiguration, NativeNettingCredit,
    NativeCreditConfiguration, ValuationContext, ValuationSettings,
)
from ingot.native_cross_currency import CrossCurrencyLgmRequest, run_cross_currency_lgm
from ingot.simulation.lgm import LGMParams
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.credit import HazardRateNodes
from ingot.market.fx_spot import FxSpotQuote

ASOF = date(2024, 2, 29)
START, END, THROUGH = date(2024, 6, 3), date(2026, 6, 3), date(2029, 6, 3)
OBSERVATIONS = (ASOF, date(2024, 9, 3), date(2025, 2, 3),
                date(2025, 11, 3), date(2026, 7, 3))
# Oriented spot = units of CAD per one foreign unit (synthetic inputs).
ROWS = (
    ("CAD", "CA", "CAD-CDOR-3M", 1.0, ql.Canada, ql.Cdor),
    ("USD", "US", "USD-LIBOR-3M", 1.35, lambda: ql.UnitedStates(ql.UnitedStates.Settlement), ql.USDLibor),
    ("EUR", "TARGET", "EUR-EURIBOR-3M", 1.48, ql.TARGET, ql.Euribor),
    ("GBP", "UK", "GBP-LIBOR-3M", 1.75, ql.UnitedKingdom, ql.GBPLibor),
    ("CHF", "CH", "CHF-LIBOR-3M", 1.55, ql.Switzerland, ql.CHFLibor),
    ("JPY", "JP", "JPY-LIBOR-3M", .009, ql.Japan, ql.JPYLibor),
    ("AUD", "AU", "AUD-BBSW-3M", .90, ql.Australia, ql.Bbsw),
    ("NZD", "NZ", "NZD-BKBM-3M", .82, ql.NewZealand,
     lambda p: ql.IborIndex("oracle-NZ", p, 2, ql.NZDCurrency(), ql.NewZealand(),
                           ql.ModifiedFollowing, False, ql.ActualActual(ql.ActualActual.ISDA))),
    ("SGD", "SG", None, 1.0, ql.Singapore, None),
    ("HKD", "HK", "HKD-HIBOR-3M", .17, ql.HongKong,
     lambda p: ql.IborIndex("oracle-HK", p, 0, ql.HKDCurrency(), ql.HongKong(),
                           ql.ModifiedFollowing, False, ql.Actual365Fixed())),
    ("ZAR", "ZA", "ZAR-JIBAR-3M", .075, ql.SouthAfrica, ql.Jibar),
)


def _market_fixture(size, *, deterministic=False):
    rows = ROWS[:size]
    currencies = tuple(r[0] for r in rows)
    domestic = currencies[0]
    spots = {c: value for c, _, _, value, _, _ in rows}
    rates = {c: .018 + .003 * i for i, c in enumerate(currencies)}
    clocks = {c: "A360" if i % 2 else "A365F" for i, c in enumerate(currencies)}

    def discount(c, t):
        return exp(-rates[c] * (t - ASOF).days / (360 if clocks[c] == "A360" else 365))

    def projection(c, t):
        return exp(-(rates[c] + .004) * (t - ASOF).days / 365)

    curves = []
    discount_roles, projection_roles, parameters = {}, {}, {}
    trades = []
    for i, (ccy, cal, index, spot, _, _) in enumerate(rows):
        disc = discount_roles[ccy] = f"disc-{ccy}"
        knots = (ASOF, OBSERVATIONS[2], THROUGH)
        curves.append(DatedCurve(disc, ccy, tuple((d, discount(ccy, d)) for d in knots), clocks[ccy]))
        parameters[ccy] = LGMParams.constant(
            0.0 if deterministic else .008 + .0007 * i, .03 + .002 * i,
            model_reference_date=ASOF,
            model_day_counter="ACT/360" if clocks[ccy] == "A360" else "ACT/365F",
            provenance="manual-configured-currencies")
        net, cp = ("netA", "cpA") if i % 2 == 0 else ("netB", "cpB")
        common = dict(currency=ccy, notional=2e6 / spot, start=START, end=END,
                      tenor="1Y", calendar=cal, convention="ModifiedFollowing",
                      term_convention="ModifiedFollowing", day_count="A365F")
        fixed = SwapLeg(payer=True, leg_type="fixed", fixed_rate=.035, **common)
        other = SwapLeg(payer=False, leg_type="fixed", fixed_rate=.037 - .0005 * i, **common)
        trades.append(Swap(f"fixed-{ccy}", cp, net, (fixed, other)))
        if index and not deterministic:
            proj = projection_roles[index] = f"proj-{index}"
            curves.append(DatedCurve(proj, ccy, tuple((d, projection(ccy, d)) for d in knots), "A365F"))
            floating = SwapLeg(payer=False, leg_type="float", index=index,
                               fixing_days_explicit=False, **{**common, "tenor": "3M"})
            trades.append(Swap(f"ibor-{ccy}", cp, net, (fixed, floating)))
        if ccy != domestic:
            trades.append(FXForward(f"fx-{ccy}", cp, net, OBSERVATIONS[3],
                                    ccy, 1e6 / spot, domestic, 1e6 * (.99 + .001 * i)))
    for i, (bought, sold) in enumerate((("AUD", "NZD"), ("SGD", "HKD"))):
        trades.append(FXForward(f"cross-{i}", "cpA", "netA", OBSERVATIONS[3],
                                bought, 1e6 / spots[bought], sold, 1.01e6 / spots[sold]))
    factors = tuple(FxLgmFactor(c, domestic, (), (0.0 if deterministic else .08 + .005 * i,))
                    for i, c in enumerate(currencies[1:]))
    dimension = 2 * size - 1
    loading = np.linspace(-.45, .5, dimension)
    correlation = np.outer(loading, loading) + np.diag(1 - loading ** 2)
    model = ModelConfiguration(parameters, discount_roles, currencies, factors,
                               tuple(map(tuple, correlation)), domestic, "ACT/365F")
    oriented_spots = tuple(FxSpotQuote(ccy, domestic, spots[ccy], "synthetic source spot", ASOF)
                           for ccy in currencies[1:])
    credit = []
    for net, cp, rate in (("netA", "cpA", .024), ("netB", "cpB", .031)):
        counterparty = HazardRateNodes(cp, ASOF, "ACT/365F", (ASOF, THROUGH),
                                       (rate, rate), "error", "synthetic credit")
        own = HazardRateNodes("own", ASOF, "ACT/365F", (ASOF, THROUGH),
                              (.018, .018), "error", "synthetic credit")
        credit.append(NativeNettingCredit(net, cp, counterparty, own, .4, .35))
    request = CrossCurrencyLgmRequest(
        ValuationContext(ASOF, domestic), Portfolio(tuple(trades)),
        MarketInputs(ASOF, tuple(curves), {}, "configured currency source"),
        MarketConfiguration("test", discount_roles, projection_roles), model,
        NativeScenarioConfiguration(OBSERVATIONS, 128, 345, .99),
        NativeCreditConfiguration(tuple(credit)), oriented_spots,
        ValuationSettings(today_fixing="historical"))
    return request, spots, discount, projection


def _oracle_cashflows(trade, projection):
    if isinstance(trade, FXForward):
        return ((trade.bought_currency, trade.maturity, trade.bought_amount),
                (trade.sold_currency, trade.maturity, -trade.sold_amount))
    results = []
    for leg in trade.legs:
        _, _, _, _, make_calendar, make_ibor = next(r for r in ROWS if r[0] == leg.currency)
        cal = make_calendar()
        schedule = ql.Schedule(ql.Date.from_date(leg.start), ql.Date.from_date(leg.end),
                               ql.Period(leg.tenor), cal, ql.ModifiedFollowing,
                               ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        dates = tuple(schedule)
        dc = ql.Actual365Fixed()
        for start, end in zip(dates, dates[1:]):
            if leg.leg_type == "float":
                index = make_ibor(ql.Period("3M"))
                fixing = index.fixingDate(start)
                value = index.valueDate(fixing)
                maturity = index.maturityDate(value)
                rate = ((projection(leg.currency, value.to_date()) /
                         projection(leg.currency, maturity.to_date()) - 1.0) /
                        index.dayCounter().yearFraction(value, maturity))
            else:
                rate = leg.fixed_rate
            amount = (-1 if leg.payer else 1) * leg.notional * rate * dc.yearFraction(start, end)
            results.append((leg.currency, end.to_date(), amount))
    return tuple(results)


@pytest.mark.parametrize("size,deterministic", [(10, False), (11, False), (10, True)])
def test_configured_cross_asset_book(size, deterministic):
    request, spots, discount, projection = _market_fixture(size, deterministic=deterministic)
    paths, exposure, xva = run_cross_currency_lgm(request)
    raw = exposure.raw_cube.marks.array
    deflated = exposure.deflated_cube.values.array
    dates = exposure.raw_cube.dates
    domestic = request.context.base_currency
    assert tuple(paths.rate_states) == request.model.currencies
    assert len(paths.fx_spots) == size - 1 and raw.shape[1] == 128
    assert np.isfinite(raw).all() and np.isfinite(deflated).all()
    # Independent QuantLib term-index dates and manual discounted cashflow
    # arithmetic at t0; zero-vol test additionally proves each future mark.
    for i, trade in enumerate(request.portfolio.trades):
        cashflows = _oracle_cashflows(trade, projection)
        for j, t in enumerate(dates if deterministic else dates[:1]):
            expected = sum(amount * discount(ccy, pay) * spots[ccy] / discount(domestic, t)
                           for ccy, pay, amount in cashflows if pay > t)
            np.testing.assert_allclose(raw[i, :, j], expected, atol=1e-7, rtol=1e-12)
    np.testing.assert_allclose(deflated, raw / paths.numeraires[domestic].T, rtol=0, atol=1e-10)
    for net in request.credit.netting_sets:
        ids = [i for i, trade in enumerate(request.portfolio.trades) if trade.netting_set == net.netting_set]
        marks = raw[ids].sum(axis=0)
        discounted_marks = deflated[ids].sum(axis=0)
        epe = np.maximum(marks, 0).mean(axis=0)
        ene = np.maximum(-marks, 0).mean(axis=0)
        dp = np.maximum(discounted_marks, 0).mean(axis=0)
        dn = np.maximum(-discounted_marks, 0).mean(axis=0)
        pfe = np.maximum(np.sort(marks, axis=0)[int(.99 * 127 + .5)], 0)
        profile, discounted = exposure.profiles[net.netting_set], exposure.deflated_profiles[net.netting_set]
        for actual, expected in ((profile.epe, epe), (profile.ene, ene), (profile.pfe, pfe),
                                 (discounted.epe, dp), (discounted.ene, dn)):
            np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-12)
        times = np.array([(d - ASOF).days / 365 for d in dates])
        cp = np.exp(-(.024 if net.netting_set == "netA" else .031) * times)
        own = np.exp(-.018 * times)
        actual = xva.by_netting_set[net.netting_set]
        assert actual.cva == pytest.approx(.6 * np.dot(dp[1:], cp[:-1] - cp[1:]), abs=1e-7)
        assert actual.dva == pytest.approx(.65 * np.dot(dn[1:], own[:-1] - own[1:]), abs=1e-7)
    if deterministic:
        for c in request.model.currencies[1:]:
            expected = np.array([spots[c] * discount(c, t) / discount(domestic, t)
                                 for t in paths.grid.calendar_dates])
            np.testing.assert_allclose(paths.fx_spots[c + domestic],
                                       np.repeat(expected[:, None], 128, axis=1), atol=1e-13, rtol=0)
    else:
        repeated_paths, repeated_exposure, _ = run_cross_currency_lgm(request)
        assert paths.identity == repeated_paths.identity
        np.testing.assert_array_equal(raw, repeated_exposure.raw_cube.marks.array)
