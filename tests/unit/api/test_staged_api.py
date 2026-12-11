"""Staged API uses the exact native LGM swap mark kernel and path identity."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DatedCurve, MarketConfiguration,
    MarketInputs, ModelConfiguration, NativeScenarioConfiguration, Portfolio,
    FXForward, Swap, SwapLeg, ValuationContext, prepare, simulate, value, exposure,
    state_coordinate_delta, paid_cashflow_ledger, run,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.simulation.lgm import LGMParams


ASOF = date(2024, 2, 29)
START = date(2024, 4, 2)
END = date(2026, 4, 2)
HORIZON = date(2028, 6, 1)


def request(*, sigma=0., observations=None):
    swap = Swap("forward-swap", "cp", "netting", (
        SwapLeg(True, "GBP", 1e6, "fixed", START, END, "1Y", "UK", "MF", "MF",
                "ACT/365F", fixed_rate=.04),
        SwapLeg(False, "GBP", 1e6, "float", START, END, "3M", "UK", "MF", "MF",
                "ACT/365F", index="GBP-LIBOR-3M", spread=.001,
                fixing_days_explicit=False),
    ))
    curves = (
        DatedCurve("discount", "GBP", ((ASOF, 1.), (date(2025, 6, 1), .96), (HORIZON, .86)), "ACT/360"),
        DatedCurve("projection", "GBP", ((ASOF, 1.), (date(2025, 6, 1), .94), (HORIZON, .83)), "ACT/365F"),
    )
    dates = observations or (ASOF, date(2025, 3, 1), END)
    return AnalyticsRequest(
        ValuationContext(ASOF, "GBP"), Portfolio((swap,)),
        MarketInputs(ASOF, curves, {}, "staged synthetic market"),
        MarketConfiguration("selected", {"GBP": "discount"}, {"GBP-LIBOR-3M": "projection"}),
        model=ModelConfiguration(
            {"GBP": LGMParams.constant(sigma, .03, model_reference_date=ASOF,
                                         model_day_counter="ACT/360")},
            {"GBP": "discount"}, ("GBP",), (), ((1.,),), "GBP", "ACT/ACT"),
        scenario=NativeScenarioConfiguration(dates, 32, 321),
        analytics=AnalyticsSelection(pricing=False, cashflows=False, simulation=True, exposure=True),
    )


def test_staged_forward_swap_reuses_identical_run_draws_and_signed_coupon_cashflows():
    req = request()
    plan = prepare(request=req)
    generated = simulate(plan=plan)
    staged = value(plan=plan, scenarios=generated)
    ordinary = run(req)
    assert generated.market.paths.array_fingerprint == ordinary.simulation.array_fingerprint
    assert staged.identity == ordinary.simulation.identity
    np.testing.assert_array_equal(staged.marks["forward-swap"],
                                  np.asarray(ordinary.exposure.raw_cube.marks[0]).T)
    # Both APIs retain the same pre-deflation cube and legal netting result.
    np.testing.assert_array_equal(staged.raw_cube.marks.array,
                                  ordinary.exposure.raw_cube.marks.array)
    staged_exposure = exposure(valuations=staged)
    assert staged_exposure.by_netting_set["netting"].epe == \
        ordinary.exposure.profiles["netting"].epe
    assert staged_exposure.by_netting_set["netting"].ene == \
        ordinary.exposure.profiles["netting"].ene
    # Ordinary exposure applies domestic numeraire deflation once, after raw
    # marks are retained for collateral and staged API consumption.
    raw = ordinary.exposure.raw_cube.marks.array
    deflated = ordinary.exposure.deflated_cube.values.array
    numeraire = ordinary.simulation.numeraires["GBP"].T[None, :, :]
    np.testing.assert_allclose(deflated, raw / numeraire, rtol=0., atol=0.)
    assert np.all(staged.paid_flows["forward-swap"][0] == 0.)
    assert np.any(staged.paid_flows["forward-swap"] != 0.)
    assert staged.paid_flows["forward-swap"].shape == staged.marks["forward-swap"].shape
    from ingot.native_scenarios import _bindings
    from ingot.scenario_pricing.lgm_swap_paths import (
        ResolvedForwardSource, iter_resolved_swap_terms,
    )
    bindings = _bindings(plan.request, plan.cashflows, generated.market)
    terms = tuple(iter_resolved_swap_terms(bindings.cashflows, staged.dates,
        bindings.observed_fixings, bindings.index_periods, bindings.index_backfills,
        bindings.asof_fixing_treatment))
    paid_date = date(2025, 4, 2)
    expected = np.zeros(len(staged.identity.path_ids))
    for flow in bindings.cashflows:
        if flow.pay_date != paid_date:
            continue
        row = 0 if flow.fixing_date is None or flow.fixing_date <= ASOF else staged.dates.index(flow.fixing_date)
        term = next(term for term in terms if term.flow == flow and term.row == row)
        rate = term.rate
        if isinstance(rate, ResolvedForwardSource):
            rate = generated.market.forward_rate(rate.index, rate.valuation_date,
                rate.period.value_date, rate.period.maturity_date, rate.period.accrual)
        expected += (flow.notional * flow.accrual * (flow.gearing * np.asarray(rate) + flow.spread)
                     * (-1. if flow.payer else 1.))
    np.testing.assert_allclose(staged.paid_flows["forward-swap"][staged.dates.index(paid_date)],
                               expected, atol=1e-10, rtol=0)
    assert set(staged_exposure.by_netting_set) == {"netting"}


def test_coupon_free_ten_day_observation_and_state_coordinate_fd():
    ten_day = date(2024, 3, 10)
    req = request(sigma=.01)
    plan = prepare(request=req)
    scenarios = simulate(plan=plan, observation_dates=(ASOF, ten_day, END))
    valuations = value(plan=plan, scenarios=scenarios)
    ten_day_row = valuations.dates.index(ten_day)
    np.testing.assert_array_equal(valuations.paid_flows["forward-swap"][ten_day_row], 0.)
    delta = state_coordinate_delta(plan=plan, scenarios=scenarios, date=ten_day,
                                   path_id=scenarios.market.paths.path_ids[0])
    assert "forward-swap" in delta and np.isfinite(delta["forward-swap"])
    from ingot.products.swap_capability import SWAP
    declared = SWAP.invoke("state_delta", plan=plan, scenarios=scenarios,
                           date=ten_day,
                           path_id=scenarios.market.paths.path_ids[0])
    assert declared == delta
    # Explicit coordinate is dPV/dx_t by finite difference; it is not a quote AAD delta.


def test_staged_overnight_swap_reuses_ordinary_marks_and_records_signed_paid_flow():
    req = request()
    trade = req.portfolio.trades[0]
    floating = replace(trade.legs[1], index="GBP-SONIA")
    req = replace(req,
        portfolio=Portfolio((replace(trade, legs=(trade.legs[0], floating)),)),
        market_configuration=MarketConfiguration(
            "selected", {"GBP": "discount"}, {"GBP-SONIA": "projection"}))
    plan = prepare(request=req)
    assert plan.overnight_coupons
    scenarios = simulate(plan=plan)
    staged = value(plan=plan, scenarios=scenarios)
    ordinary = run(req)
    np.testing.assert_array_equal(scenarios.market.paths.array_fingerprint,
                                  ordinary.simulation.array_fingerprint)
    np.testing.assert_array_equal(staged.raw_cube.marks.array,
                                  ordinary.exposure.raw_cube.marks.array)
    pay_dates = {coupon.pay_date for coupon in plan.overnight_coupons}
    assert pay_dates
    for payment in pay_dates:
        row = staged.dates.index(payment)
        assert np.any(staged.paid_flows[trade.trade_id][row] != 0.)
    assert staged.identity == ordinary.simulation.identity


def test_value_rejects_mismatched_model_and_curve_scope():
    plan = prepare(request=request())
    scenarios = simulate(plan=plan)
    different = prepare(request=request(sigma=.02))
    with pytest.raises(ValueError, match="different request economics"):
        value(plan=different, scenarios=scenarios)


def test_supplied_state_pricing_does_not_call_generator(monkeypatch):
    from ingot.native_lgm_generation import PreparedNativeLgmMarket
    plan = prepare(request=request())
    scenarios = simulate(plan=plan)

    def forbidden(*args, **kwargs):
        raise AssertionError("value must not generate paths")

    monkeypatch.setattr(PreparedNativeLgmMarket, "generate", forbidden)
    supplied = value(plan=plan, scenarios=scenarios.market)
    assert supplied.identity == scenarios.market.paths.identity


def test_staged_scope_fails_closed_for_non_swap_products():
    req = request()
    fx = FXForward("fx", "cp", "netting", END, "GBP", 1e6, "USD", 1.1e6)
    with pytest.raises(UnsupportedAnalyticsError, match="single-currency native LGM term swaps"):
        prepare(request=replace(req, portfolio=Portfolio((fx,))))


def test_same_marks_feed_paid_in_gap_closeout_and_path_identity_guard():
    from ingot import PairedCollateralRequest
    from ingot.collateral.types import (
        CsaTerms, MarginEventSchedule, CloseoutSchedule,
        GapCashflowAccumulationFactors,
    )
    from ingot.collateral import accumulate_gap_cashflows

    plan = prepare(request=request())
    scenarios = simulate(plan=plan)
    valuations = value(plan=plan, scenarios=scenarios)
    ledger = paid_cashflow_ledger(valuations=valuations, netting_set="netting")
    default, close = date(2025, 3, 1), date(2025, 4, 2)
    assert any(default < day <= close for day in ledger.payment_dates)
    schedule = CloseoutSchedule((default,), (close,))
    factors = GapCashflowAccumulationFactors(
        ledger.ledger_id, "identity-gap-factor", ledger.payment_ids,
        schedule.default_dates, schedule.closeout_dates,
        (tuple(tuple(1. for _ in valuations.identity.path_ids) for _ in ledger.payment_ids),),
        "GBP", valuations.identity.path_ids, valuations.identity)
    gap = accumulate_gap_cashflows(ledger, schedule, factors)
    margin = MarginEventSchedule(valuations.dates, valuations.dates[1:])
    paired = PairedCollateralRequest("netting", CsaTerms(currency="GBP"), margin,
                                     schedule, gap)
    result = exposure(valuations=valuations, collateral=paired)
    closeout = result.closeout
    assert result.unsecured_by_netting_set is result.by_netting_set
    assert result.collateralized_closeout is closeout
    assert set(result.collateralized_by_netting_set) == {"netting"}
    assert closeout.identity == valuations.identity
    assert closeout.gap_source_ledger_id == ledger.ledger_id
    assert closeout.gap_included_payment_ids[0]

    wrong_ids = tuple(reversed(ledger.path_ids))
    wrong = replace(ledger, path_ids=wrong_ids,
                    identity=replace(ledger.identity, path_ids=wrong_ids))
    bad_gap = accumulate_gap_cashflows(wrong, schedule, replace(factors,
        identity=wrong.identity, path_ids=wrong_ids))
    with pytest.raises(ValueError, match="exact valuation scenario"):
        exposure(valuations=valuations, collateral=replace(paired, gap_cashflows=bad_gap))

    doubled = replace(ledger, amounts=tuple(tuple(2. * amount for amount in row)
                                              for row in ledger.amounts))
    doubled_gap = accumulate_gap_cashflows(doubled, schedule, factors)
    assert doubled_gap.amounts == tuple(tuple(2. * amount for amount in row)
                                       for row in gap.amounts)
    with pytest.raises(ValueError, match="exact valuation paid-flow ledger"):
        exposure(valuations=valuations,
                 collateral=replace(paired, gap_cashflows=doubled_gap))


def test_paired_collateral_history_and_closeout_share_one_vm_recurrence(monkeypatch):
    import ingot.collateral.closeout as closeout_kernel
    from ingot import PairedCollateralRequest
    from ingot.collateral.types import (
        CsaTerms, MarginEventSchedule, CloseoutSchedule,
        GapCashflowAccumulationFactors,
    )
    from ingot.collateral import accumulate_gap_cashflows

    plan = prepare(request=request())
    scenarios = simulate(plan=plan)
    valuations = value(plan=plan, scenarios=scenarios)
    ledger = paid_cashflow_ledger(valuations=valuations, netting_set="netting")
    schedule = CloseoutSchedule((date(2025, 3, 1),), (date(2025, 4, 2),))
    factors = GapCashflowAccumulationFactors(
        ledger.ledger_id, "paired-pass", ledger.payment_ids,
        schedule.default_dates, schedule.closeout_dates,
        (tuple(tuple(1. for _ in valuations.identity.path_ids)
               for _ in ledger.payment_ids),),
        "GBP", valuations.identity.path_ids, valuations.identity)
    gap = accumulate_gap_cashflows(ledger, schedule, factors)
    paired = PairedCollateralRequest("netting", CsaTerms(currency="GBP"),
        MarginEventSchedule(valuations.dates, valuations.dates[1:]), schedule, gap)
    original = closeout_kernel._collateral_paths_with_snapshots
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs.get("snapshot_dates", ()))
        return original(*args, **kwargs)

    monkeypatch.setattr(closeout_kernel, "_collateral_paths_with_snapshots", counted)
    result = exposure(valuations=valuations, collateral=paired)
    assert len(calls) == 1
    assert result.collateral.dates == valuations.dates
    assert result.collateralized_by_netting_set["netting"].epe is not None


def test_offsetting_swap_coupons_cancel_in_gap_and_closeout():
    from ingot import PairedCollateralRequest
    from ingot.collateral.types import (
        CsaTerms, MarginEventSchedule, CloseoutSchedule,
        GapCashflowAccumulationFactors,
    )
    from ingot.collateral import accumulate_gap_cashflows

    req = request()
    swap = req.portfolio.trades[0]
    offset = replace(swap, trade_id="offset-swap",
                     legs=tuple(replace(leg, payer=not leg.payer) for leg in swap.legs))
    req = replace(req, portfolio=Portfolio((swap, offset)))
    plan = prepare(request=req)
    scenarios = simulate(plan=plan)
    valuations = value(plan=plan, scenarios=scenarios)
    for day in valuations.dates:
        np.testing.assert_array_equal(
            valuations.marks[swap.trade_id][valuations.dates.index(day)]
            + valuations.marks[offset.trade_id][valuations.dates.index(day)], 0.0)
    ledger = paid_cashflow_ledger(valuations=valuations, netting_set="netting")
    assert {payment_id.split(":", 1)[0] for payment_id in ledger.payment_ids} == {
        swap.trade_id, offset.trade_id}
    default, close = date(2025, 3, 1), date(2025, 4, 2)
    schedule = CloseoutSchedule((default,), (close,))
    factors = GapCashflowAccumulationFactors(
        ledger.ledger_id, "offsetting-trades", ledger.payment_ids,
        schedule.default_dates, schedule.closeout_dates,
        (tuple(tuple(1. for _ in valuations.identity.path_ids)
               for _ in ledger.payment_ids),),
        "GBP", valuations.identity.path_ids, valuations.identity)
    gap = accumulate_gap_cashflows(ledger, schedule, factors)
    np.testing.assert_array_equal(gap.amounts, np.zeros((1, len(valuations.identity.path_ids))))
    paired = PairedCollateralRequest("netting", CsaTerms(currency="GBP"),
        MarginEventSchedule(valuations.dates, valuations.dates[1:]), schedule, gap)
    result = exposure(valuations=valuations, collateral=paired)
    np.testing.assert_array_equal(result.collateralized_closeout.raw_exposure,
                                  np.zeros((1, len(valuations.identity.path_ids))))
