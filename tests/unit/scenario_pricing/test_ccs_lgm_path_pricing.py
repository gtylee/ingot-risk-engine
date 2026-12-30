from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
import QuantLib as ql

from ingot.curve_views import curve_fingerprint
from ingot.adapters.product_inputs.ore_term_swaps import OreTermSwapPortfolio
from ingot.adapters.scenario_inputs.exposure_swap_closeout import (
    term_swap_closeout_inputs, term_swap_paid_cashflow_ledger,
)
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.trades import Swap, SwapLeg
from ingot.products.ccs import (
    CCSContract, CCSContractBook, CCSCoupon, CCSPrincipalEvent, ResetNotional,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.ccs_lgm import price_ccs_lgm_marks, price_ccs_lgm_paths
from ingot.scenario_pricing.ccs_lgm_types import (
    LgmCCSFXBackfill, LgmCCSFXResetPeriod, LgmCCSIndexBackfill,
    LgmCCSIndexPeriod, LgmCCSPathBindings,
)
from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import (
    LgmFXFixingConvention, build_lgm_ccs_path_bindings,
    resolve_ore_fx_fixing_conventions,
)
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import (
    build_lgm_swap_path_bindings, price_lgm_swap_path_marks,
)
from ingot.scenario_pricing.lgm_sticky_swap_paths import price_lgm_swap_path_marks_sticky_date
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
    return LgmScenarioMarket(paths, spec,
        {"EUR": LgmCurveBinding("EUR", "EUR", curves["EUR"]),
         "USD": LgmCurveBinding("USD", "USD", curves["USD"])},
        {"USD-LIBOR-3M": LgmCurveBinding("USD", "Yield/USD/USD3M", projection)})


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


def _bindings(book, market, *, observed_fixings=None):
    period = LgmCCSIndexPeriod(DATES[2], DATES[3], 0.25)
    index_backfill = LgmCCSIndexBackfill(DATES[2], DATES[2], DATES[2], DATES[3], 0.25)
    reset_period = LgmCCSFXResetPeriod(DATES[1], DATES[2])
    fx_backfill = LgmCCSFXBackfill(DATES[2], DATES[2], DATES[3])
    return LgmCCSPathBindings(
        book, market, {("CCS-ANALYTIC", 1, 1): period},
        observed_fixings or {}, {}, {("EUR/USD", DATES[1]): reset_period},
        {("CCS-ANALYTIC", 1, 1): index_backfill},
        {("EUR/USD", DATES[1]): fx_backfill})


def _price():
    market = _market()
    book = _book()
    bindings = _bindings(book, market)
    return market, book, price_ccs_lgm_paths(bindings), bindings


def test_ccs_future_marks_revalue_fixed_reset_and_floating_legs_on_lgm_scenarios():
    market, _book_value, values, bindings = _price()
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

    # ORE's FixingManager backfills DATES[1] from the DATES[2] market update,
    # without inserting a path date or interpolating the intervening state.
    reset_quote = market.fx_forward("EUR", "USD", DATES[2], DATES[3])
    reset_at_fix = 1_000_000.0 / reset_quote
    eur_amount = reset_at_fix * 0.5 * (0.03 + 0.001)
    eur_leg = market.cashflow_mark("EUR", eur_amount, DATES[2], DATES[3])
    realized_rate = market.forward_rate(
        "USD-LIBOR-3M", DATES[2], DATES[2], DATES[3], 0.25)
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
    marks_only = price_ccs_lgm_marks(bindings)
    assert marks_only.dates == DATES
    assert marks_only.identity == market.paths.identity
    np.testing.assert_array_equal(marks_only.marks[trade], values.marks[trade])
    marks_deflated = marks_only.deflated(market)[trade]
    np.testing.assert_allclose(
        marks_deflated, marks_only.marks[trade] / market.paths.numeraires["EUR"],
        rtol=0, atol=1e-12)


def test_ccs_observed_history_and_exact_fixing_dates_fail_closed():
    market = _market()
    book = _book()
    period = LgmCCSIndexPeriod(DATES[2], DATES[3], 0.25)
    index_backfill = LgmCCSIndexBackfill(DATES[2], DATES[2], DATES[2], DATES[3], 0.25)
    fx_period = LgmCCSFXResetPeriod(DATES[1], DATES[2])
    fx_backfill = LgmCCSFXBackfill(DATES[2], DATES[2], DATES[3])
    with pytest.raises(ValueError, match="future dates"):
        LgmCCSPathBindings(
            book, market, {("CCS-ANALYTIC", 1, 1): period},
            {("USD-LIBOR-3M", DATES[1]): 0.04}, {},
            {("EUR/USD", DATES[1]): fx_period},
            {("CCS-ANALYTIC", 1, 1): index_backfill},
            {("EUR/USD", DATES[1]): fx_backfill})
    with pytest.raises(ValueError, match="FX reset periods"):
        LgmCCSPathBindings(book, market,
            {("CCS-ANALYTIC", 1, 1): period}, {}, {}, {},
            {("CCS-ANALYTIC", 1, 1): index_backfill})
    with pytest.raises(ValueError, match="index periods"):
        LgmCCSPathBindings(book, market, {}, {}, {},
            {("EUR/USD", DATES[1]): fx_period})


def test_ore_backfill_uses_first_scenario_update_after_fixing():
    market = _market()
    book = _book()
    coupon = book.contracts[0].coupons[1]
    altered_period = LgmCCSIndexPeriod(DATES[2] + timedelta(days=1),
                                       DATES[3], 0.25)
    bindings = LgmCCSPathBindings(
        book, market, {("CCS-ANALYTIC", 1, 1): altered_period}, {}, {},
        {("EUR/USD", DATES[1]): LgmCCSFXResetPeriod(DATES[1], DATES[2])},
        {("CCS-ANALYTIC", 1, 1): LgmCCSIndexBackfill(
            DATES[2], DATES[2], DATES[2], DATES[3], 0.25)},
        {("EUR/USD", DATES[1]): LgmCCSFXBackfill(DATES[2], DATES[2], DATES[3])})
    values = price_ccs_lgm_marks(bindings)
    assert values.dates == DATES
    assert values.identity.path_ids == (17, 23)
    assert np.isfinite(values.marks["CCS-ANALYTIC"]).all()


def test_source_schedule_uses_ore_fixing_manager_dates_without_new_path_events():
    market = _market()
    book = _book()
    index = ql.Euribor3M()
    convention = LgmFXFixingConvention(
        "EUR/USD", "EUR", "USD",
        ql.JointCalendar(ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement),
                         ql.UnitedKingdom()), 2,
    )
    bindings = build_lgm_ccs_path_bindings(
        book, market, ibor_indices={"USD-LIBOR-3M": index},
        fx_conventions={"EUR/USD": convention},
        observed_fixings={}, observed_fx_fixings={},
    )
    coupon_key = ("CCS-ANALYTIC", 1, 1)
    fx_key = ("EUR/USD", DATES[1])
    expected_fixing = index.fixingCalendar().adjust(
        ql.Date.from_date(DATES[2]), ql.Following)
    assert bindings.index_backfills[coupon_key].update_date == DATES[2]
    assert bindings.index_backfills[coupon_key].forecast_fixing_date == date(
        expected_fixing.year(), expected_fixing.month(), expected_fixing.dayOfMonth())
    expected_fx_fixing = convention.fixing_calendar.adjust(
        ql.Date.from_date(DATES[2]), ql.Following)
    assert bindings.fx_reset_backfills[fx_key].forecast_fixing_date == date(
        expected_fx_fixing.year(), expected_fx_fixing.month(), expected_fx_fixing.dayOfMonth())
    assert bindings.index_backfills[coupon_key].value_date == date(
        index.valueDate(expected_fixing).year(), index.valueDate(expected_fixing).month(),
        index.valueDate(expected_fixing).dayOfMonth())
    assert market.paths.grid.calendar_dates == DATES
    assert market.paths.path_ids == (17, 23)
    with pytest.raises(ValueError, match="orientation"):
        build_lgm_ccs_path_bindings(
            book, market, ibor_indices={"USD-LIBOR-3M": index},
            fx_conventions={"EUR/USD": LgmFXFixingConvention(
                "EUR/USD", "USD", "EUR", convention.fixing_calendar, 2)},
            observed_fixings={}, observed_fx_fixings={},
        )


def test_fx_index_forward_uses_spot_and_fixing_settlement_dates():
    market = _market()
    spot_date, fixing_date = DATES[1], DATES[3]
    result = market.fx_index_forward(
        "EUR", "USD", DATES[0], spot_date, fixing_date)
    expected = (market.fx_spot("EUR", "USD", DATES[0])
                * market.conditional_bond("EUR", DATES[0], fixing_date)
                / market.conditional_bond("EUR", DATES[0], spot_date)
                * market.conditional_bond("USD", DATES[0], spot_date)
                / market.conditional_bond("USD", DATES[0], fixing_date))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)
    assert not np.allclose(
        result, market.fx_forward("EUR", "USD", DATES[0], fixing_date),
        rtol=0, atol=1e-12)


def test_ore_fx_fixing_convention_resolves_configured_calendar_and_spot_days():
    raw = b"""<Conventions><FX><Id>FX-A-B</Id><SpotDays>3</SpotDays>
      <SourceCurrency>AAA</SourceCurrency><TargetCurrency>BBB</TargetCurrency>
      <PointsFactor>10000</PointsFactor><AdvanceCalendar>TARGET</AdvanceCalendar>
      <SpotRelative>true</SpotRelative></FX></Conventions>"""
    convention = resolve_ore_fx_fixing_conventions(raw, {"FX-A-B"})["FX-A-B"]
    assert convention.base_currency == "AAA"
    assert convention.quote_currency == "BBB"
    assert convention.settlement_days == 3
    with pytest.raises(ValueError, match="missing selected"):
        resolve_ore_fx_fixing_conventions(raw, {"FX-MISSING"})
    unsupported = raw.replace(b"<SpotRelative>true</SpotRelative>", b"")
    with pytest.raises(ValueError, match="unsupported ORE FX"):
        resolve_ore_fx_fixing_conventions(unsupported, {"FX-A-B"})


def test_same_day_irs_fixing_forecasts_at_t0_and_backfills_first_update():
    from ingot.domain.cashflows import CashflowSpec
    from ingot.scenario_pricing.lgm_swap_paths import (
        build_lgm_swap_path_bindings, price_lgm_swap_path_marks,
    )

    market = _market()
    name = "USD-LIBOR-3M"
    index = ql.IborIndex("TestIndex", ql.Period("3M"), 2, ql.USDCurrency(),
                         ql.NullCalendar(), ql.ModifiedFollowing, False, ql.Actual360())
    start, end = ASOF+timedelta(days=2), DATES[3]
    fixed = CashflowSpec("LocalIRS",0,1,end,start,end,.5,1e6,True,"USD",fixed_rate=.03)
    floating = CashflowSpec("LocalIRS",1,1,end,start,end,.5,1e6,False,"USD",
                            index=name,fixing_date=ASOF)
    kwargs = dict(ibor_indices={name:index}, fixing_days_by_leg={("LocalIRS",1):2})
    bindings = build_lgm_swap_path_bindings((fixed,floating),market,observed_fixings={},**kwargs)
    assert bindings.index_backfills[("LocalIRS",1,1)].update_date == DATES[1]
    marks = price_lgm_swap_path_marks(bindings).marks["LocalIRS"]
    period = bindings.index_periods[("LocalIRS",1,1)]
    today = market.forward_rate(name,ASOF,period.value_date,period.maturity_date,period.accrual)
    update = bindings.index_backfills[("LocalIRS",1,1)].period
    first = market.forward_rate(name,DATES[1],update.value_date,update.maturity_date,update.accrual)
    np.testing.assert_allclose(marks[0],market.cashflow_mark("USD",.5e6*(today-.03),ASOF,end))
    for row in (1,2):
        np.testing.assert_allclose(marks[row],
            market.cashflow_mark("USD",.5e6*(first-.03),DATES[row],end))
    assert not np.allclose(marks[1],market.cashflow_mark("USD",.5e6*(today-.03),DATES[1],end))

    # An observed today's fixing is used at t0, but native FixingManager
    # overwrites it with the first update for the subsequent scenario rows.
    observed = build_lgm_swap_path_bindings((fixed,floating),market,
        observed_fixings={(name,ASOF):.05},**kwargs)
    marked = price_lgm_swap_path_marks(observed).marks["LocalIRS"]
    np.testing.assert_allclose(marked[0],market.cashflow_mark("USD",.5e6*(.05-.03),ASOF,end))
    np.testing.assert_array_equal(marked[1:],marks[1:])


def test_resolved_api_t0_fixing_is_not_overwritten_by_ore_update():
    from dataclasses import replace
    from ingot.domain.cashflows import CashflowSpec
    from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
    from ingot.scenario_pricing.lgm_swap_paths import (
        build_lgm_swap_path_bindings, price_lgm_swap_path_marks,
    )

    market = _market()
    name = "USD-LIBOR-3M"
    index = ql.IborIndex("TestIndex", ql.Period("3M"), 2, ql.USDCurrency(),
                         ql.NullCalendar(), ql.ModifiedFollowing, False, ql.Actual360())
    start, end = ASOF+timedelta(days=2), DATES[3]
    fixed = CashflowSpec("LocalIRS",0,1,end,start,end,.5,1e6,True,"USD",fixed_rate=.03)
    floating = CashflowSpec("LocalIRS",1,1,end,start,end,.5,1e6,False,"USD",
                            index=name,fixing_date=ASOF)
    source = build_lgm_swap_path_bindings((fixed,floating),market,
        ibor_indices={name:index}, fixing_days_by_leg={("LocalIRS",1):2},
        observed_fixings={(name,ASOF):.05})
    api = replace(source, index_periods={}, index_backfills={},
                  asof_fixing_treatment=AsOfFixingTreatment.RESOLVED_AT_T0)
    actual = price_lgm_swap_path_marks(api).marks["LocalIRS"]
    for row, day in enumerate(DATES[:-1]):
        np.testing.assert_allclose(actual[row],
            market.cashflow_mark("USD",.5e6*(.05-.03),day,end))
    with pytest.raises(ValueError, match="missing historical swap fixing"):
        replace(api, observed_fixings={})


def test_source_term_swap_paid_ledger_uses_signed_coupon_cashflows_and_fx():
    market = _market()
    name = "USD-LIBOR-3M"
    index = ql.IborIndex("TestIndex", ql.Period("3M"), 2, ql.USDCurrency(),
                         ql.NullCalendar(), ql.ModifiedFollowing, False, ql.Actual360())
    start, payment = ASOF + timedelta(days=2), ASOF + timedelta(days=60)
    fixed = CashflowSpec("IRS", 0, 1, payment, start, payment, .5, 1_000_000,
                         True, "USD", fixed_rate=.03)
    floating = CashflowSpec("IRS", 1, 1, payment, start, payment, .5, 1_000_000,
                            False, "USD", index=name, spread=.001, fixing_date=start)
    book = OreTermSwapPortfolio(
        (Swap("IRS", "CP", "NS", (
            SwapLeg(True, "USD", 1_000_000, "fixed", start, payment, "3M", "US", "MF", "MF",
                    "ACT/360", fixed_rate=.03),
            SwapLeg(False, "USD", 1_000_000, "float", start, payment, "3M", "US", "MF", "MF",
                    "ACT/360", index=name, fixing_days=2),
        )),),
        (fixed, floating), {name: index}, {("IRS", 1): 2}, {},
        (("portfolioFile", "a" * 64),), "b" * 64,
    )
    bindings = build_lgm_swap_path_bindings(
        book.cashflows, market, ibor_indices=book.ibor_indices,
        fixing_days_by_leg=book.fixing_days_by_leg, observed_fixings={},
    )
    ledger = term_swap_paid_cashflow_ledger(book, bindings, netting_set="NS")

    assert ledger.payment_dates == (payment, payment)
    assert ledger.payment_ids == ('["IRS",0,1]', '["IRS",1,1]')
    np.testing.assert_allclose(ledger.amounts[0], -15000 * market.fx_spot("USD", "EUR", DATES[1]))
    rate = market.forward_rate(name, DATES[1],
        bindings.index_backfills[("IRS", 1, 1)].period.value_date,
        bindings.index_backfills[("IRS", 1, 1)].period.maturity_date,
        bindings.index_backfills[("IRS", 1, 1)].period.accrual)
    np.testing.assert_allclose(ledger.amounts[1],
        500000 * (rate + .001) * market.fx_spot("USD", "EUR", DATES[1]))
    assert ledger.currency == "EUR" and ledger.identity == market.paths.identity
    marked = price_lgm_swap_path_marks_sticky_date(
        bindings, type("StickyGrid", (), {"mode": "StickyDate",
            "valuation_to_close_out": ((DATES[1], DATES[2]),)})())
    inputs = term_swap_closeout_inputs(
        book, bindings, marked, netting_set="NS", mark_mpor_mode="StickyDate")
    assert inputs.marks.trade_ids == ("IRS",)
    assert inputs.assignments.netting_sets == ("NS",)
    assert inputs.payments == ledger
    assert inputs.mark_mpor_mode == "StickyDate"
    ordinary = price_lgm_swap_path_marks(bindings)
    assert not np.array_equal(marked.marks["IRS"][2], ordinary.marks["IRS"][2])
    with pytest.raises(ValueError, match="provenance"):
        term_swap_closeout_inputs(
            book, bindings, ordinary, netting_set="NS", mark_mpor_mode="StickyDate")


def test_actual_date_source_swap_closeout_defaults_bothpay_and_reverses_with_trade_sign():
    from ingot.adapters.scenario_inputs.exposure_product_closeout import closeout_with_selected_csa
    from ingot.collateral import CsaTerms, CloseoutSchedule, MarginEventSchedule
    from ingot.exposure import NumerairePaths

    market = _market()
    name = "USD-LIBOR-3M"
    index = ql.IborIndex("TestIndex", ql.Period("3M"), 2, ql.USDCurrency(),
                         ql.NullCalendar(), ql.ModifiedFollowing, False, ql.Actual360())
    start, payment = ASOF + timedelta(days=2), ASOF + timedelta(days=60)
    fixed = CashflowSpec("IRS", 0, 1, payment, start, payment, .5, 1_000_000,
                         True, "USD", fixed_rate=.03)
    floating = CashflowSpec("IRS", 1, 1, payment, start, payment, .5, 1_000_000,
                            False, "USD", index=name, spread=.001, fixing_date=start)
    book = OreTermSwapPortfolio(
        (Swap("IRS", "CP", "NS", (
            SwapLeg(True, "USD", 1_000_000, "fixed", start, payment, "3M", "US", "MF", "MF",
                    "ACT/360", fixed_rate=.03),
            SwapLeg(False, "USD", 1_000_000, "float", start, payment, "3M", "US", "MF", "MF",
                    "ACT/360", index=name, fixing_days=2),
        )),),
        (fixed, floating), {name: index}, {("IRS", 1): 2}, {},
        (("portfolioFile", "a" * 64),), "b" * 64,
    )
    bindings = build_lgm_swap_path_bindings(
        book.cashflows, market, ibor_indices=book.ibor_indices,
        fixing_days_by_leg=book.fixing_days_by_leg, observed_fixings={},
    )
    marks = price_lgm_swap_path_marks(bindings)
    inputs = term_swap_closeout_inputs(book, bindings, marks, netting_set="NS")
    default, close = DATES[1], DATES[2]
    assert default < payment <= close
    numeraires = NumerairePaths(
        DATES, np.ones((len(market.paths.path_ids), len(DATES))),
        market.paths.identity.day_counter, market.paths.identity.path_ids,
        market.paths.identity,
    )
    margins = MarginEventSchedule(DATES, ())
    schedule = CloseoutSchedule((default,), (close,))

    actual = closeout_with_selected_csa(
        inputs, margins, schedule, numeraires, CsaTerms(currency="EUR"),
        initial_vm=40_000.0,
    )
    expected_mark = np.asarray(inputs.marks.marks.row(0))[:, DATES.index(close)]
    assert actual.cashflow_mode == "BothPay"
    assert actual.gap_included_payment_ids == ((),)
    np.testing.assert_array_equal(
        actual.frozen_collateral, np.full((1, len(market.paths.path_ids)), 40_000.0))
    np.testing.assert_array_equal(actual.raw_exposure[0], expected_mark - 40_000.0)

    reversed_trade = replace(book.trades[0], legs=tuple(
        replace(leg, payer=not leg.payer) for leg in book.trades[0].legs))
    reversed_book = replace(book, trades=(reversed_trade,), cashflows=tuple(
        replace(flow, payer=not flow.payer) for flow in book.cashflows))
    reversed_bindings = build_lgm_swap_path_bindings(
        reversed_book.cashflows, market, ibor_indices=reversed_book.ibor_indices,
        fixing_days_by_leg=reversed_book.fixing_days_by_leg, observed_fixings={},
    )
    reversed_marks = price_lgm_swap_path_marks(reversed_bindings)
    reversed_inputs = term_swap_closeout_inputs(
        reversed_book, reversed_bindings, reversed_marks, netting_set="NS")
    reversed_result = closeout_with_selected_csa(
        reversed_inputs, margins, schedule, numeraires, CsaTerms(currency="EUR"),
        initial_vm=-40_000.0,
    )
    np.testing.assert_allclose(reversed_result.raw_exposure[0], -np.asarray(actual.raw_exposure[0]),
                               atol=1e-9, rtol=0)



def test_shared_fx_fixing_keeps_each_trade_reset_principal_and_coupon_amount():
    market = _market()
    template = _book().contracts[0]
    coupon = template.coupons[0]
    # Same oriented FX quote and date, but distinct contractual principals.
    # Also cover reverse payer sign on the second cashflow.
    def scaled(trade_id, factor, reverse=False):
        reset = replace(coupon.reset_notional, foreign_amount=1_000_000*factor)
        local = replace(coupon, trade_id=trade_id, reset_notional=reset, payer=reverse)
        event = CCSPrincipalEvent(trade_id, 0, f"{trade_id}:final", "final",
            DATES[3], "EUR", reverse, 1, None, reset)
        return replace(template, trade_id=trade_id, coupons=(local,), principal_events=(event,))

    first, second = scaled("small", 1), scaled("large", 2.5, True)
    single = CCSContractBook((first,), "a"*64, "b"*64)
    both = replace(single, contracts=(first, second))
    convention = LgmFXFixingConvention("EUR/USD", "EUR", "USD", ql.TARGET(), 2)

    def bind(book):
        return build_lgm_ccs_path_bindings(book, market, ibor_indices={},
            fx_conventions={"EUR/USD": convention}, observed_fixings={}, observed_fx_fixings={})

    individual, combined = bind(single), bind(both)
    assert dict(individual.fx_reset_periods) == dict(combined.fx_reset_periods)
    assert dict(individual.fx_reset_backfills) == dict(combined.fx_reset_backfills)
    assert tuple(combined.fx_reset_backfills) == (("EUR/USD", DATES[1]),)

    a, b = price_ccs_lgm_paths(individual), price_ccs_lgm_paths(combined)
    np.testing.assert_array_equal(a.marks["small"], b.marks["small"])
    np.testing.assert_allclose(b.marks["large"], -2.5*b.marks["small"], rtol=1e-14, atol=1e-9)
    np.testing.assert_allclose(b.paid["large"], -2.5*b.paid["small"], rtol=1e-14, atol=1e-9)
    ledger = {flow.flow_id: flow for flow in b.ledger}
    # Both realized coupon and principal use one pseudo quote, multiplied by
    # their own contractual principal and direction.
    for suffix in ("0:1:coupon", "final"):
        np.testing.assert_allclose(ledger[f"large:{suffix}"].local_amount,
            -2.5*ledger[f"small:{suffix}"].local_amount, rtol=1e-14, atol=1e-9)
    flipped = replace(second.coupons[0].reset_notional,
                      fx_base_currency="USD", fx_quote_currency="EUR")
    bad = replace(second, coupons=(replace(second.coupons[0], reset_notional=flipped),),
                  principal_events=())
    with pytest.raises(ValueError, match="conflicting quote orientations"):
        bind(replace(both, contracts=(first, bad)))
    # Direct typed bindings must not bypass the source-index validation.
    with pytest.raises(ValueError, match="conflicting quote orientations"):
        replace(combined, book=replace(both, contracts=(first, bad)))


def test_source_ccs_asof_rate_and_fx_fixing_forecast_then_update_not_freeze():
    from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
    from ingot.scenario_pricing.ccs_lgm_cashflows import CcsPathCashflows
    market=_market()
    original=_book()
    contract=original.contracts[0]
    fixed,float_coupon=contract.coupons
    reset=replace(fixed.reset_notional,fixing_date=ASOF)
    fixed=replace(fixed,reset_notional=reset)
    float_coupon=replace(float_coupon,fixing_date=ASOF)
    book=replace(original,contracts=(replace(contract,coupons=(fixed,float_coupon)),))
    index=ql.IborIndex("USD-test",ql.Period("3M"),2,ql.USDCurrency(),
                       ql.NullCalendar(),ql.ModifiedFollowing,False,ql.Actual360())
    convention=LgmFXFixingConvention("EUR/USD","EUR","USD",ql.NullCalendar(),2)
    kwargs=dict(ibor_indices={"USD-LIBOR-3M":index},fx_conventions={"EUR/USD":convention},
                asof_fixing_treatment=AsOfFixingTreatment.ORE_UPDATE_INTERVAL)
    observed=build_lgm_ccs_path_bindings(book,market,**kwargs,
        observed_fixings={("USD-LIBOR-3M",ASOF):.99},observed_fx_fixings={("EUR/USD",ASOF):1.9})
    projected=build_lgm_ccs_path_bindings(book,market,**kwargs,observed_fixings={},observed_fx_fixings={})
    assert next(iter(observed.index_backfills.values())).update_date==DATES[1]
    assert next(iter(observed.fx_reset_backfills.values())).update_date==DATES[1]
    evaluator=CcsPathCashflows(observed)
    np.testing.assert_array_equal(evaluator.coupon_rate(float_coupon,ASOF,evaluator.backfilled_rates()),[.99,.99])
    np.testing.assert_array_equal(evaluator.reset_quote(reset,ASOF,evaluator.backfilled_fx()),[1.9,1.9])
    assert not np.array_equal(price_ccs_lgm_marks(observed).marks["CCS-ANALYTIC"][0],
                              price_ccs_lgm_marks(projected).marks["CCS-ANALYTIC"][0])
    np.testing.assert_array_equal(price_ccs_lgm_marks(observed).marks["CCS-ANALYTIC"][1:],
                                  price_ccs_lgm_marks(projected).marks["CCS-ANALYTIC"][1:])


def test_vector_fx_reset_preserves_scalar_orientation_and_rejects_bad_quotes(monkeypatch):
    from ingot.scenario_pricing.ccs_lgm_cashflows import CcsPathCashflows
    market = _market()
    reset = _book().contracts[0].coupons[0].reset_notional
    evaluator = CcsPathCashflows(_bindings(_book(), market))
    count = len(market.paths.path_ids)
    quote = np.linspace(.8, 1.4, count)
    monkeypatch.setattr(CcsPathCashflows, "reset_quote", lambda *args: quote)
    for oriented in (reset, replace(reset, fx_base_currency="USD", fx_quote_currency="EUR")):
        actual = evaluator.reset_notional(oriented, "EUR", DATES[1], None, {})
        expected = np.asarray([oriented.amount(float(x)) for x in quote])
        np.testing.assert_array_equal(actual, expected)
    for invalid in (0., -1., np.nan, np.inf):
        quote[0] = invalid
        with pytest.raises(ValueError, match="finite and positive"):
            evaluator.reset_notional(reset, "EUR", DATES[1], None, {})


def test_parent_bound_slices_preserve_actual_reset_marks_and_identity():
    from ingot.simulation.path_slices import ParentBoundPathSlice
    parent = _market()
    book = _book()
    bindings = _bindings(book, parent)
    full = price_ccs_lgm_marks(bindings)
    for i in range(len(parent.paths.path_ids)):
        selected = ParentBoundPathSlice.from_parent(parent.paths, i, i+1)
        child_market = replace(parent, paths=selected.paths)
        child_market._moving_curve.reuse_source_geometry(parent._moving_curve)
        child = price_ccs_lgm_marks(replace(bindings, market=child_market))
        assert child.identity.path_ids == parent.paths.path_ids[i:i+1]
        assert child.identity != full.identity
        for trade in full.marks:
            np.testing.assert_array_equal(child.marks[trade], full.marks[trade][:, i:i+1])
    selected = ParentBoundPathSlice.from_parent(parent.paths, 0, 1)
    altered = replace(selected.paths, rate_states={**selected.paths.rate_states,
        'EUR': selected.paths.rate_states['EUR'] + .01})
    with pytest.raises(ValueError, match='slice values'):
        replace(selected, paths=altered)
    with pytest.raises(ValueError, match='contiguous'):
        ParentBoundPathSlice.from_parent(parent.paths, 1, 3)


def test_batched_raw_native_storage_all_paths_and_global_pfe_with_odd_tail():
    from types import SimpleNamespace
    from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import ExposureCCSLgmRun
    from ingot.adapters.scenario_inputs.ore_exposure_paths import OreExposureGeneratedPaths
    from ingot.adapters.scenario_inputs.ore_exposure_model import FxSpotBinding
    from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
    from ingot.adapters.scenario_inputs.exposure_swap_path_batches import (
        default_swap_path_batch_size, price_batched_swap_marks,
    )
    from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments, aggregate_exposures
    from ingot.exposure.array_storage import NativeStoredFloat32Array
    source = _market()
    full_ids = tuple(range(7))
    def tile(mapping):
        return {key: np.tile(value, (1,4))[:, :7] for key, value in mapping.items()}
    paths = replace(source.paths, path_ids=full_ids,
        identity=replace(source.paths.identity, path_ids=full_ids),
        rate_states=tile(source.paths.rate_states), fx_spots=tile(source.paths.fx_spots),
        numeraires=tile(source.paths.numeraires))
    source = replace(source, paths=paths)
    generated = OreExposureGeneratedPaths(paths, ('IR:EUR','IR:USD','FX:USDEUR'), 'synthetic', 17,
        (('input','a'*64),), ('EUR','USD','Yield/USD/USD3M','FX/USD/EUR'),
        (('EUR','EUR'),('USD','USD')), (('EUR','EUR'),('USD','USD')),
        (('USD-LIBOR-3M','Yield/USD/USD3M'),), (FxSpotBinding('USDEUR','USDEUR','FX/USD/EUR',False),),
        (('lgmcalibration','config'),('fxcalibration','config'),('simulation','config')))
    run = ExposureCCSLgmRun(generated, source)
    ids = ('near-offset-one','near-offset-two','different-legal-net')
    book = SimpleNamespace(trade_ids=ids, maturities=dict.fromkeys(ids, DATES[-1]))
    seen = []
    def quote(_assembly, child, b):
        ids_child = child.generated_paths.scenarios.path_ids
        seen.append(ids_child)
        marks = np.array([np.arange(len(DATES))*i + 1_000_000 for i in ids_child], dtype=float).T
        residual = np.array([np.arange(len(DATES))*i for i in ids_child], dtype=float).T
        return ExposureLinearPortfolioMarks({ids[0]:marks, ids[1]:-marks+residual, ids[2]:marks},
            b.maturities, DATES, child.generated_paths.scenarios.identity, paths.model_spec_fingerprint)
    marks, raw, stored = price_batched_swap_marks(None, run, book, path_batch_size=3, price=quote)
    assert seen == [(0,1,2), (3,4,5), (6,)]
    assert raw.identity == stored.identity == paths.identity
    assert isinstance(stored.values, NativeStoredFloat32Array)
    assert stored.values.nbytes == np.asarray(raw.marks).size * 4
    full = quote(None,run,book)
    expected = np.stack([full[k].T for k in ids])
    np.testing.assert_array_equal(raw.marks, expected)
    np.testing.assert_array_equal(stored.values, (expected/paths.numeraires['EUR'].T).astype(np.float32))
    assert np.shares_memory(marks[ids[0]], raw.marks.array)
    with pytest.raises(ValueError):
        marks[ids[0]].setflags(write=True)
    metadata = marks[ids[0]]
    metadata.shape = (len(DATES),1,7)
    assert marks[ids[0]].shape == (len(DATES),7)
    assignment = NettingAssignments(ids, ('net','net','other'))
    widened = DiscountedMarkCube(ids, DATES, np.asarray(stored.values,dtype=float), raw.currency,
        raw.clock_id, raw.path_ids, raw.identity)
    assert aggregate_exposures(stored,assignment,quantile=.95) == aggregate_exposures(widened,assignment,quantile=.95)
    assert default_swap_path_batch_size(84,243) == 2048
    assert default_swap_path_batch_size(1000,243) < 2048
    assert default_swap_path_batch_size(10**7,243) == 1


def test_ccs_tensor_graph_retains_fixing_reset_and_contiguous_path_dependencies():
    torch = pytest.importorskip("torch")
    from contextlib import nullcontext
    from ingot.numerical.backend import NumericalBackend
    from ingot.scenario_pricing.ccs_lgm_torch import (
        evaluate_torch_ccs_lgm_marks, price_torch_ccs_lgm_marks,
    )

    source = _market()
    bound = _bindings(_book(), source)

    class TensorMarket:
        """Test all CCS product dependencies, not a raw ORE market graph."""
        def __init__(self, shifts, path_start=0, path_stop=2):
            self.source_market, self.paths = source, source.paths
            self.measure_currency = source.measure_currency
            self.backend = NumericalBackend.torch("cpu")
            self.shifts = shifts
            self.path_start, self.path_stop = path_start, path_stop
            self.path_count = path_stop-path_start

        def const(self, values):
            return self.backend.array(np.array(values[self.path_start:self.path_stop],
                                               dtype=np.float64, copy=True))

        def reuse_bonds_by_row(self):
            return nullcontext()

        def conditional_bond(self, currency, valuation, maturity, *, curve=None):
            base = self.const(source.conditional_bond(currency, valuation, maturity, curve=curve))
            return base * torch.exp(-self.shifts[0] * ((maturity-valuation).days/365.))

        def forward_rate(self, index, valuation, value, maturity, accrual):
            # A distinct live projection shift, including ORE pseudo-fixing rows.
            base = self.const(source.forward_rate(index, valuation,value,maturity,accrual))
            return base + self.shifts[1]

        def fx_spot(self, base, quote, valuation):
            spot = self.const(source.fx_spot(base,quote,valuation))
            direction = 1 if quote == self.measure_currency else -1
            return spot * torch.exp(direction * self.shifts[2])

        def fx_forward(self, base, quote, valuation, maturity):
            return self.fx_spot(base,quote,valuation)*self.conditional_bond(
                base,valuation,maturity)/self.conditional_bond(quote,valuation,maturity)

        def fx_index_forward(self, base, quote, valuation, spot_date, fixing_value):
            return self.fx_spot(base,quote,valuation)*(
                self.conditional_bond(base,valuation,fixing_value) /
                self.conditional_bond(base,valuation,spot_date))*(
                self.conditional_bond(quote,valuation,spot_date) /
                self.conditional_bond(quote,valuation,fixing_value))

        def cashflow_mark(self, currency, amount, valuation, payment):
            value=amount*self.conditional_bond(currency,valuation,payment)
            return value if currency==self.measure_currency else value*self.fx_spot(
                currency,self.measure_currency,valuation)

    base = torch.zeros(3,dtype=torch.float64,requires_grad=True)
    graph = evaluate_torch_ccs_lgm_marks(bound,TensorMarket(base))
    primal = price_torch_ccs_lgm_marks(bound,TensorMarket(base))
    native = price_ccs_lgm_marks(bound)
    assert primal.identity==native.identity and primal.source_sha256==native.source_sha256
    for trade in native.marks:
        np.testing.assert_allclose(primal.marks[trade],native.marks[trade],atol=2e-10,rtol=1e-13)
    objective = sum(value[:-1].sum() for value in graph.values())
    (gradient,) = torch.autograd.grad(objective,base)
    assert torch.isfinite(gradient).all() and (gradient.abs()>0).all()
    def objective_at(values):
        return sum(v[:-1].sum() for v in evaluate_torch_ccs_lgm_marks(bound,TensorMarket(values)).values())
    h=1e-5
    for i in range(3):
        bump=torch.zeros_like(base);bump[i]=h
        expected=(objective_at(bump)-objective_at(-bump))/(2*h)
        torch.testing.assert_close(gradient[i],expected,atol=1e-4,rtol=1e-7)
    # Recompute using a later date and a contiguous path slice; backfilled
    # dependencies still come from the original earlier source update dates.
    slab=evaluate_torch_ccs_lgm_marks(bound,TensorMarket(base,1,2),date_start=2,date_stop=4)
    for trade,values in slab.items():
        torch.testing.assert_close(values,graph[trade][2:4,1:2],rtol=0,atol=0)
    with pytest.raises(ValueError,match="complete bound path axes"):
        price_torch_ccs_lgm_marks(bound,TensorMarket(base,1,2))
    bad=TensorMarket(base);bad.source_market=_market()
    with pytest.raises(ValueError,match="exact bound source"):
        evaluate_torch_ccs_lgm_marks(bound,bad)


@pytest.mark.parametrize("width", (127, 257))
def test_paired_swap_sink_keeps_only_native_depths_and_global_axis(width):
    from types import SimpleNamespace
    from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import ExposureCCSLgmRun
    from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
    from ingot.adapters.scenario_inputs.exposure_swap_path_batches import price_batched_paired_swap_marks
    from ingot.adapters.scenario_inputs.ore_exposure_generated_paths import OreExposureGeneratedPaths
    from ingot.adapters.scenario_inputs.ore_exposure_model import FxSpotBinding
    from ingot.ore_definitions.types import CloseOutGrid, PeriodSpec
    from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube
    from ingot.exposure.array_storage import NativeStoredFloat32Array

    source = _market()
    full_ids = tuple(range(263))
    def tile(mapping):
        return {key: np.tile(value, (1, 132))[:, :263] for key, value in mapping.items()}
    paths = replace(source.paths, path_ids=full_ids,
        identity=replace(source.paths.identity, path_ids=full_ids),
        rate_states=tile(source.paths.rate_states), fx_spots=tile(source.paths.fx_spots),
        numeraires=tile(source.paths.numeraires))
    source = replace(source, paths=paths, fixing_update_dates=DATES)
    grid = CloseOutGrid(PeriodSpec(1, "W", "1W"), "ActualDate", DATES[1:3], DATES[2:],
        DATES[1:], (True, True, False), (False, True, True),
        tuple(zip(DATES[1:3], DATES[2:])))
    generated = OreExposureGeneratedPaths(paths, ('IR:EUR','IR:USD','FX:USDEUR'), 'synthetic', 17,
        (('input','a'*64),), ('EUR','USD','Yield/USD/USD3M','FX/USD/EUR'),
        (('EUR','EUR'),('USD','USD')), (('EUR','EUR'),('USD','USD')),
        (('USD-LIBOR-3M','Yield/USD/USD3M'),), (FxSpotBinding('USDEUR','USDEUR','FX/USD/EUR',False),),
        (('lgmcalibration','config'),('fxcalibration','config'),('simulation','config')), closeout_grid=grid)
    run = ExposureCCSLgmRun(generated, source)
    ids = ('long', 'offset')
    book = SimpleNamespace(trade_ids=ids, maturities=dict.fromkeys(ids, DATES[-1]))
    seen = []
    def quote(_assembly, child, b):
        ids_child = child.generated_paths.scenarios.path_ids
        assert child.pricing_market.fixing_update_dates == DATES
        seen.append(ids_child)
        raw = np.array([np.arange(len(DATES)) * i + 1_000_001.1 for i in ids_child], dtype=float).T
        return ExposureLinearPortfolioMarks({'long': raw, 'offset': -raw}, b.maturities,
            DATES, child.generated_paths.scenarios.identity, paths.model_spec_fingerprint)
    default, closeout = price_batched_paired_swap_marks(None, run, book,
        path_batch_size=width, price=quote)
    assert seen == [full_ids[start:start+width] for start in range(0, len(full_ids), width)]
    assert default.identity == closeout.identity == paths.identity
    assert default.path_ids == closeout.path_ids == full_ids
    assert default.dates == closeout.dates == (DATES[0], *grid.valuation_dates)
    assert isinstance(default.values, NativeStoredFloat32Array)
    assert isinstance(closeout, NativeRawCloseoutCube)
    assert default.values.nbytes == closeout.marks.nbytes == len(ids)*len(full_ids)*len(default.dates)*4
    full = quote(None, run, book)
    raw = np.stack([full[t].T for t in ids])
    stored = (raw / paths.numeraires['EUR'].T).astype(np.float32)
    want_closeout = raw[:, :, [0, 2, 3]].astype(np.float32)
    want_closeout[:, :, 0] = stored[:, :, 0]
    np.testing.assert_array_equal(default.values.array, stored[:, :, [0, 1, 2]])
    np.testing.assert_array_equal(closeout.marks.array, want_closeout)
    with pytest.raises(ValueError):
        closeout.marks.array.setflags(write=True)

    def bad_quote(a, child, b):
        quoted = quote(a, child, b)
        values = dict(quoted.values_by_trade)
        altered = values['long'].copy()
        # A non-constant t0 in the last slab is rejected before float32.
        if child.generated_paths.scenarios.path_ids[0] > 0:
            altered[0] += .00001
        values['long'] = altered
        return replace(quoted, values_by_trade=values)
    with pytest.raises(ValueError, match="time-zero"):
        price_batched_paired_swap_marks(None, run, book, path_batch_size=width, price=bad_quote)
