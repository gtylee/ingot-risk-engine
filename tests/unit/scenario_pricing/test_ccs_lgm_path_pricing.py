from datetime import date, timedelta

import numpy as np
import pytest

from ingot.curve_views import curve_fingerprint
from ingot.products.ccs import (
    CCSContract, CCSContractBook, CCSCoupon, ResetNotional,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.ccs_lgm import (
    LgmCCSFXResetPeriod, LgmCCSIndexPeriod, LgmCCSPathBindings,
    price_ccs_lgm_paths,
)
from ingot.scenario_pricing.lgm_market import LgmProjectionCurve, LgmScenarioMarket
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec, FxLgmFactor
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint


ASOF = date(2024, 1, 1)
DATES = tuple(ASOF + timedelta(days=days) for days in (0, 36, 91, 182))
TIMES = tuple((day - ASOF).days / 360.0 for day in DATES)


class _Curve:
    def __init__(self, rate, *, model_clock="ACT/365F"):
        self.reference_date = ASOF
        self.day_counter = model_clock
        self.interpolation = "flat-continuous"
        self.horizon = 2.0
        self.provenance = f"analytic:{rate}:{model_clock}"
        self.extrapolation_policy = "flat-continuous"
        self.rate = float(rate)

    def time_from_date(self, day):
        return (day - ASOF).days / 360.0

    def discount(self, time):
        return float(np.exp(-self.rate * float(time)))

    def instantaneous_forward(self, time):
        return self.rate


def _market():
    grid = SimulationGrid(DATES, TIMES, "ACT/360")
    curves = {"EUR": _Curve(0.021), "USD": _Curve(0.034)}
    projection = _Curve(0.039, model_clock="ACT/360")
    params = {
        "EUR": LGMParams.constant(0.012, 0.025, model_reference_date=ASOF,
            model_day_counter="ACT/365F", provenance="manual-EUR-LGM"),
        "USD": LGMParams.constant(0.018, 0.031, model_reference_date=ASOF,
            model_day_counter="ACT/365F", provenance="manual-USD-LGM"),
    }
    factor = FxLgmFactor("USD", "EUR", (), (0.12,))
    spec = CrossAssetLgmSpec("EUR", ("EUR", "USD"), tuple(params.items()),
        tuple(curves.items()), (factor,),
        ((1.0, 0.1, 0.05), (0.1, 1.0, -0.08), (0.05, -0.08, 1.0)),
        "LGM", "ACT/360")
    rates = {
        "EUR": np.array([[0.0, 0.0], [0.011, -0.008], [0.019, -0.014], [0.025, -0.02]]),
        "USD": np.array([[0.0, 0.0], [-0.009, 0.014], [-0.016, 0.024], [-0.022, 0.03]]),
    }
    fx = {"USDEUR": np.array([[0.91, 0.91], [0.925, 0.897], [0.94, 0.88], [0.95, 0.86]])}
    numeraires = {}
    for currency in ("EUR", "USD"):
        model = LGM1F(params[currency])
        values = np.vstack([model.numeraire(t, rates[currency][row], curves[currency])
                            for row, t in enumerate(TIMES)])
        numeraires[currency] = values / values[0].copy()
    ids = {
        **{currency: curve_fingerprint(curve, DATES, TIMES)
           for currency, curve in curves.items()},
        "Yield/USD/USD3M": curve_fingerprint(projection, DATES, TIMES),
    }
    identity = ScenarioIdentity("ccs-lgm-test", "EUR", "EUR", "LGM", ASOF,
                                "ACT/360", (17, 23))
    paths = ScenarioPaths(rates, fx, numeraires, grid, (17, 23), "EUR", "EUR", "LGM",
        identity, {key: parameter_fingerprint(value) for key, value in params.items()},
        "analytic-cross-asset-spec", ids, _grid_fingerprint(grid))
    return LgmScenarioMarket(paths, spec, {
        "USD-LIBOR-3M": LgmProjectionCurve("USD", "Yield/USD/USD3M", projection)})


def _book():
    reset = ResetNotional(
        foreign_currency="USD", foreign_amount=1_000_000.0,
        source_fx_index="EUR/USD", resolved_fx_index="EUR/USD",
        fixing_date=DATES[1], domestic_currency="EUR",
        fx_base_currency="EUR", fx_quote_currency="USD")
    fixed_domestic = CCSCoupon(
        "CCS-ANALYTIC", 0, 1, DATES[1], DATES[3], DATES[3], 0.5,
        "EUR", False, 0.03, None, 0.001, None, None, reset, None)
    floating_foreign = CCSCoupon(
        "CCS-ANALYTIC", 1, 1, DATES[2], DATES[3], DATES[3], 0.25,
        "USD", True, None, "USD-LIBOR-3M", 0.002, DATES[1],
        1_000_000.0, None, None)
    contract = CCSContract("CCS-ANALYTIC", "CP", "NS",
                           (fixed_domestic, floating_foreign), (), ("EUR", "USD"))
    return CCSContractBook((contract,), "a" * 64, "b" * 64)


def _price():
    market = _market()
    book = _book()
    period = LgmCCSIndexPeriod(DATES[2], DATES[3], 0.25)
    bindings = LgmCCSPathBindings(
        book, market, {("CCS-ANALYTIC", 1, 1): period}, {}, {},
        {("EUR/USD", DATES[1]): LgmCCSFXResetPeriod(DATES[1], DATES[2])})
    return market, book, price_ccs_lgm_paths(bindings)


def test_ccs_future_marks_revalue_fixed_reset_and_floating_legs_on_lgm_scenarios():
    market, _book_value, values = _price()
    trade = "CCS-ANALYTIC"
    eur_reset = 1_000_000.0 * market.fx_forward("USD", "EUR", DATES[0], DATES[2])
    eur_amount_t0 = eur_reset * 0.5 * (0.03 + 0.001)
    eur_leg_t0 = market.cashflow_mark("EUR", eur_amount_t0, DATES[0], DATES[3])

    usd_rate_t0 = market.forward_rate(
        "USD-LIBOR-3M", DATES[0], DATES[2], DATES[3], 0.25)
    usd_amount_t0 = -1_000_000.0 * 0.25 * (usd_rate_t0 + 0.002)
    usd_leg_t0 = market.cashflow_mark("USD", usd_amount_t0, DATES[0], DATES[3])
    np.testing.assert_allclose(values.marks[trade][0], eur_leg_t0 + usd_leg_t0,
                               rtol=0, atol=1e-8)

    # At DATES[2], both the DATES[1] reset and index fixing are known from
    # their exact path state. Revaluation uses today's moved curves and spot.
    reset_at_fix = 1_000_000.0 * market.fx_spot("USD", "EUR", DATES[1])
    eur_amount = reset_at_fix * 0.5 * (0.03 + 0.001)
    eur_leg = market.cashflow_mark("EUR", eur_amount, DATES[2], DATES[3])
    realized_rate = market.forward_rate(
        "USD-LIBOR-3M", DATES[1], DATES[2], DATES[3], 0.25)
    usd_amount = -1_000_000.0 * 0.25 * (realized_rate + 0.002)
    usd_leg = market.cashflow_mark("USD", usd_amount, DATES[2], DATES[3])
    np.testing.assert_allclose(values.marks[trade][2], eur_leg + usd_leg,
                               rtol=0, atol=1e-8)

    assert np.array_equal(values.marks[trade][3], np.zeros(2))
    assert np.all(values.paid[trade][3] != 0)
    ledger = {flow.flow_id: flow for flow in values.ledger}
    np.testing.assert_allclose(
        ledger["CCS-ANALYTIC:0:1:coupon"].local_amount, eur_amount,
        rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        ledger["CCS-ANALYTIC:1:1:coupon"].local_amount, usd_amount,
        rtol=0, atol=1e-8)
    np.testing.assert_allclose(values.paid[trade][3],
        eur_amount + usd_amount * market.fx_spot("USD", "EUR", DATES[3]),
        rtol=0, atol=1e-8)

    raw_marks, deflated_paid = values.deflated(market)
    np.testing.assert_allclose(raw_marks[trade][2],
        values.marks[trade][2] / market.paths.numeraires["EUR"][2],
        rtol=0, atol=1e-12)
    np.testing.assert_allclose(deflated_paid[trade][3],
        values.paid[trade][3] / market.paths.numeraires["EUR"][3],
        rtol=0, atol=1e-12)


def test_ccs_observed_history_and_exact_fixing_dates_fail_closed():
    market = _market()
    book = _book()
    period = LgmCCSIndexPeriod(DATES[2], DATES[3], 0.25)
    with pytest.raises(ValueError, match="future dates"):
        LgmCCSPathBindings(
            book, market, {("CCS-ANALYTIC", 1, 1): period},
            {("USD-LIBOR-3M", DATES[1]): 0.04}, {},
            {("EUR/USD", DATES[1]): LgmCCSFXResetPeriod(DATES[1], DATES[2])})
    with pytest.raises(ValueError, match="FX reset periods"):
        LgmCCSPathBindings(book, market,
            {("CCS-ANALYTIC", 1, 1): period}, {}, {}, {})
    with pytest.raises(ValueError, match="index periods"):
        LgmCCSPathBindings(book, market, {}, {}, {},
            {("EUR/USD", DATES[1]): LgmCCSFXResetPeriod(DATES[1], DATES[2])})


def test_ccs_cashflows_require_exact_observation_and_payment_dates():
    market = _market()
    book = _book()
    coupon = book.contracts[0].coupons[1]
    altered_period = LgmCCSIndexPeriod(DATES[2] + timedelta(days=1),
                                       DATES[3], 0.25)
    bindings = LgmCCSPathBindings(
        book, market, {("CCS-ANALYTIC", 1, 1): altered_period}, {}, {},
        {("EUR/USD", DATES[1]): LgmCCSFXResetPeriod(DATES[1], DATES[2])})
    with pytest.raises(ValueError, match="exact scenario grid"):
        price_ccs_lgm_paths(bindings)
