"""Credit-only updates must never generate paths, reprice or reaggregate marks."""
from dataclasses import replace
from datetime import timedelta
from math import exp

import numpy as np
import pytest

from ingot.credit.curves import SurvivalProbabilityNodes
from ingot.domain.analytics_request import Portfolio
from ingot.domain.native_analytics import NativeCreditConfiguration
from ingot.exposure import native as native_exposure
from ingot import native_cross_currency, native_lgm_generation
from ingot.incremental import credit as incremental
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request


def _request(paths=64):
    """Actual two-currency swap/FX book, with two separate legal nets."""
    base = cross_request(paths=paths)
    net1 = base.credit.netting_sets[0]
    net2 = replace(net1, netting_set="second", counterparty="second-counterparty",
                   counterparty_curve=replace(net1.counterparty_curve, obligor="second-counterparty"))
    trades = tuple(replace(trade, counterparty=net2.counterparty, netting_set=net2.netting_set)
                   if i % 2 else trade for i, trade in enumerate(base.portfolio.trades))
    return replace(base, portfolio=Portfolio(trades=trades),
                   credit=NativeCreditConfiguration(netting_sets=(net1, net2)))


def _changed_credit(credit, changes):
    return NativeCreditConfiguration(netting_sets=tuple(
        replace(row, **changes.get(row.netting_set, {})) for row in credit.netting_sets
    ))


def _hazard(row, rate):
    return replace(row.counterparty_curve, rates=(rate,) * len(row.counterparty_curve.rates))


def _count_calls(monkeypatch):
    counts = {name: 0 for name in ("simulation", "swap", "fx", "exposure", "cold_credit", "credit_only")}

    def wrap(module, attribute, name):
        original = getattr(module, attribute)
        def counted(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)
        monkeypatch.setattr(module, attribute, counted)

    wrap(native_lgm_generation, "simulate_cross_asset_paths", "simulation")
    wrap(native_cross_currency, "price_lgm_swap_path_marks", "swap")
    wrap(native_cross_currency, "price_lgm_fx_forward", "fx")
    wrap(native_cross_currency, "native_exposure_from_marks", "exposure")
    wrap(native_exposure, "compute_cva_dva", "cold_credit")
    wrap(incremental, "compute_cva_dva", "credit_only")
    return counts


def _assert_cold_parity(updated, original):
    paths, exposure, xva = native_cross_currency.run_cross_currency_lgm(updated.request)
    assert paths.identity == updated.paths.identity
    assert paths.array_fingerprint == updated.paths.array_fingerprint
    assert exposure == updated.exposure
    assert xva == updated.xva
    assert updated.paths is original.paths
    assert updated.exposure is original.exposure
    assert updated.exposure.raw_cube is original.exposure.raw_cube
    assert updated.exposure.deflated_cube is original.exposure.deflated_cube
    assert updated.receipt.scenario_identity == original.receipt.scenario_identity
    assert updated.receipt.valuation_source_digest == original.receipt.valuation_source_digest
    assert updated.receipt.basis == "native_static_uncollateralized_bilateral"
    assert updated.receipt.integration == "deflated_right_endpoint_survival_decrements"


def test_exact_credit_only_cold_parity_and_changed_net_call_counts(monkeypatch):
    counts = _count_calls(monkeypatch)
    request = _request()
    base = incremental.prepare_credit_only_xva(request)
    assert counts == {"simulation": 1, "swap": 1, "fx": 2,
                      "exposure": 1, "cold_credit": 2, "credit_only": 0}
    assert base.receipt.generation == 0
    assert base.receipt.parent_generation_id is None
    assert base.receipt.changed_netting_sets == ("net", "second")

    row = request.credit.netting_sets[0]
    credit = _changed_credit(request.credit, {
        "net": {"counterparty_curve": _hazard(row, .07)},
    })
    result = incremental.rerun_credit_only_xva(base, credit=credit)
    assert counts == {"simulation": 1, "swap": 1, "fx": 2,
                      "exposure": 1, "cold_credit": 2, "credit_only": 1}
    assert result.receipt.generation == 1
    assert result.receipt.parent_generation_id == base.receipt.generation_id
    assert result.receipt.credit_digest != base.receipt.credit_digest
    assert result.receipt.changed_netting_sets == ("net",)
    assert result.receipt.reused_netting_sets == ("second",)
    assert result.xva.by_netting_set["net"].cva > base.xva.by_netting_set["net"].cva
    assert result.xva.by_netting_set["net"].dva == base.xva.by_netting_set["net"].dva
    assert result.xva.by_netting_set["second"] is base.xva.by_netting_set["second"]
    _assert_cold_parity(result, base)
    assert counts == {"simulation": 2, "swap": 2, "fx": 4,
                      "exposure": 2, "cold_credit": 4, "credit_only": 1}


def test_shared_own_curve_and_recovery_changes_reuse_exact_exposures(monkeypatch):
    counts = _count_calls(monkeypatch)
    base = incremental.prepare_credit_only_xva(_request())
    first, second = base.request.credit.netting_sets
    own = replace(first.own_curve, rates=(.06,) * len(first.own_curve.rates))
    credit = _changed_credit(base.request.credit, {
        "net": {"own_curve": own, "counterparty_recovery": .2},
        "second": {"own_curve": own, "own_recovery": .1},
    })
    result = incremental.rerun_credit_only_xva(base, credit=credit)
    assert counts["credit_only"] == 2
    assert counts["simulation"] == counts["exposure"] == counts["swap"] == 1
    assert counts["fx"] == 2
    assert result.receipt.changed_netting_sets == ("net", "second")
    assert result.receipt.reused_netting_sets == ()
    assert result.xva.by_netting_set["net"].cva == pytest.approx(
        base.xva.by_netting_set["net"].cva * .8 / (1 - first.counterparty_recovery))
    assert result.xva.by_netting_set["second"].cva == base.xva.by_netting_set["second"].cva
    assert result.xva.by_netting_set["net"].dva > base.xva.by_netting_set["net"].dva
    assert result.xva.by_netting_set["second"].dva > base.xva.by_netting_set["second"].dva
    _assert_cold_parity(result, base)

    # Explicit survival-node data, not only hazard-node curves, use the
    # same independent native survival adapter and XVA integration.
    cp = second.counterparty_curve
    survival = SurvivalProbabilityNodes(
        obligor=cp.obligor, reference_date=cp.reference_date, day_counter=cp.day_counter,
        dates=cp.dates, probabilities=tuple(exp(-.04 * (d - cp.reference_date).days / 365)
                                             for d in cp.dates),
        extrapolation="error", provenance="synthetic revised survival source",
    )
    next_credit = _changed_credit(result.request.credit, {"second": {"counterparty_curve": survival}})
    final = incremental.rerun_credit_only_xva(result, credit=next_credit)
    assert counts["credit_only"] == 3
    assert final.receipt.generation == 2
    assert final.receipt.parent_generation_id == result.receipt.generation_id
    assert final.xva.by_netting_set["net"] is result.xva.by_netting_set["net"]
    _assert_cold_parity(final, base)


def test_same_exact_credit_noop_and_order_only_update(monkeypatch):
    counts = _count_calls(monkeypatch)
    base = incremental.prepare_credit_only_xva(_request())
    before = counts.copy()
    equal_credit = NativeCreditConfiguration(netting_sets=tuple(
        replace(row) for row in base.request.credit.netting_sets))
    assert incremental.rerun_credit_only_xva(base, credit=equal_credit) is base
    assert counts == before

    reversed_credit = NativeCreditConfiguration(netting_sets=equal_credit.netting_sets[::-1])
    reordered = incremental.rerun_credit_only_xva(base, credit=reversed_credit)
    assert counts == before
    assert reordered.receipt.generation == 1
    assert reordered.receipt.changed_netting_sets == ()
    assert reordered.receipt.reused_netting_sets == ("second", "net")
    assert tuple(reordered.xva.by_netting_set) == ("second", "net")
    assert all(row is base.xva.by_netting_set[key] for key, row in reordered.xva.by_netting_set.items())
    _assert_cold_parity(reordered, base)


def test_reject_changed_noncredit_source_and_mismatched_legal_credit():
    base = incremental.prepare_credit_only_xva(_request())
    req = base.request
    first, second = req.credit.netting_sets
    credit = _changed_credit(req.credit, {"net": {"counterparty_recovery": .1}})
    incremental.assert_credit_only_source(base, replace(req, credit=credit))
    incremental.assert_credit_only_source(base, replace(req, market=replace(req.market)))

    curve = req.market.curves[0]
    changed_curve = replace(curve, knots=curve.knots[:-1] +
                            ((curve.knots[-1][0], curve.knots[-1][1] * .98),))
    trade = req.portfolio.trades[-1]
    changed_trade = replace(trade, bought_amount=trade.bought_amount * 2.)
    # Same dimensions and sometimes even same scenario identity are not
    # sufficient to accept a noncredit change (e.g. notional or netting).
    changes = (
        replace(req, market=replace(req.market, curves=(changed_curve,) + req.market.curves[1:])),
        replace(req, market=replace(req.market, provenance="changed source")),
        replace(req, market=replace(req.market,
                                   fixings={("unused-index", req.context.asof): .01})),
        replace(req, spots=(replace(req.spots[0], rate=req.spots[0].rate * 1.01),)),
        replace(req, model=replace(req.model, rate_parameters=dict(req.model.rate_parameters) | {
            req.context.base_currency: replace(
                req.model.rate_parameters[req.context.base_currency], alpha_values=(.021,))
        })),
        replace(req, portfolio=Portfolio(trades=req.portfolio.trades[:-1] + (changed_trade,))),
        replace(req, portfolio=Portfolio(trades=req.portfolio.trades[::-1])),
        replace(req, portfolio=Portfolio(trades=req.portfolio.trades[:-1] +
                                        (replace(trade, netting_set="new-legal-net"),))),
        replace(req, scenario=replace(req.scenario, seed=req.scenario.seed+1)),
        replace(req, scenario=replace(req.scenario, pfe_quantile=.99)),
        replace(req, settings=replace(req.settings, today_fixing="projected")),
    )
    for changed in changes:
        with pytest.raises(ValueError, match="changed outside"):
            incremental.assert_credit_only_source(base, changed)

    missing = NativeCreditConfiguration(netting_sets=(first,))
    wrong_cp = replace(first, counterparty="wrong", counterparty_curve=replace(
        first.counterparty_curve, obligor="wrong"))
    wrong_ref = replace(first, counterparty_curve=replace(
        first.counterparty_curve, reference_date=first.counterparty_curve.reference_date - timedelta(days=1),
        dates=(first.counterparty_curve.dates[0] - timedelta(days=1), *first.counterparty_curve.dates[1:])),
        own_curve=replace(
            first.own_curve, reference_date=first.own_curve.reference_date - timedelta(days=1),
            dates=(first.own_curve.dates[0] - timedelta(days=1), *first.own_curve.dates[1:])))
    wrong_own = replace(first, own_curve=replace(first.own_curve, obligor="other-own"))
    for change, error in (
        (missing, "exactly"),
        (NativeCreditConfiguration(netting_sets=(wrong_cp, second)), "counterparty/reference"),
        (NativeCreditConfiguration(netting_sets=(wrong_ref, second)), "counterparty/reference"),
        (NativeCreditConfiguration(netting_sets=(wrong_own, second)), "own obligor"),
    ):
        with pytest.raises(ValueError, match=error):
            incremental.rerun_credit_only_xva(base, credit=change)

    # No untyped CSA/MPOR/funding input or caller-supplied mark artifact.
    with pytest.raises(TypeError, match="typed native static credit"):
        incremental.rerun_credit_only_xva(base, credit={"csa": "active"})
    with pytest.raises(TypeError, match="unexpected keyword"):
        incremental.rerun_credit_only_xva(base, credit=credit, funding_curve="funding")
    with pytest.raises(TypeError, match="must be prepared"):
        replace(base, exposure=base.exposure)
    with pytest.raises(TypeError, match="trusted native credit generation"):
        incremental.rerun_credit_only_xva((base.paths, base.exposure, base.xva), credit=credit)
    from tests.unit.numerical.test_lgm_xva_aad import request as single_currency_request
    with pytest.raises(TypeError, match="cross-currency static lane"):
        incremental.prepare_credit_only_xva(single_currency_request(req.context.base_currency))
    # Reject credit mismatches before performing a cold simulation too.
    with pytest.raises(ValueError, match="exactly"):
        incremental.prepare_credit_only_xva(replace(req, credit=missing))


def test_failed_survival_or_second_net_integration_does_not_mutate_generation(monkeypatch):
    base = incremental.prepare_credit_only_xva(_request())
    first, second = base.request.credit.netting_sets
    original_xva = base.xva
    original_receipt = base.receipt
    raw = base.exposure.raw_cube.marks.array
    before_bytes = raw.tobytes()
    invalid = replace(second.counterparty_curve, dates=(base.request.context.asof,),
                      rates=(.04,))
    too_short = _changed_credit(base.request.credit, {
        "net": {"counterparty_recovery": .2},
        "second": {"counterparty_curve": invalid},
    })
    with pytest.raises(ValueError, match="exceeds hazard node horizon"):
        incremental.rerun_credit_only_xva(base, credit=too_short)
    assert base.xva is original_xva and base.receipt is original_receipt
    assert raw.tobytes() == before_bytes
    with pytest.raises(ValueError):
        raw[0, 0, 0] = 0.

    valid = _changed_credit(base.request.credit, {
        "net": {"counterparty_recovery": .2},
        "second": {"own_recovery": .2},
    })
    compute = incremental.compute_cva_dva
    count = 0
    def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("deliberate second-net failure")
        return compute(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(incremental, "compute_cva_dva", fail_second)
        with pytest.raises(RuntimeError, match="second-net failure"):
            incremental.rerun_credit_only_xva(base, credit=valid)
    assert count == 2 and base.xva is original_xva and base.receipt is original_receipt
    assert raw.tobytes() == before_bytes
    result = incremental.rerun_credit_only_xva(base, credit=valid)
    _assert_cold_parity(result, base)


@pytest.mark.parametrize("selected_calendar", ["schedule", "index_fixing"])
def test_selected_quantlib_calendar_drift_rejects_reuse_until_restored(selected_calendar):
    """Real schedule/index holiday overrides change cold marks despite identical source."""
    import QuantLib as ql
    from ingot.conventions.calendars import resolve_calendar
    from ingot.conventions.runtime import quantlib_runtime_identity

    request = _request()
    base = incremental.prepare_credit_only_xva(request)
    original_runtime = quantlib_runtime_identity()
    assert base.receipt.quantlib_runtime_identity == original_runtime
    if selected_calendar == "schedule":
        calendar = resolve_calendar(request.portfolio.trades[0].legs[0].calendar)
        holiday = ql.Date(2, 4, 2025)
    else:
        # This fixture uses UK settlement for schedules but London Stock
        # Exchange for the actual selected index's fixing calendar.
        index = request.portfolio.trades[0].legs[1].index
        calendar = request.market.index_conventions.make(index).fixingCalendar()
        holiday = ql.Date(27, 3, 2024)
    assert calendar.isBusinessDay(holiday)
    assert holiday not in calendar.removedHolidays()
    changed_credit = _changed_credit(request.credit, {
        "net": {"counterparty_curve": _hazard(request.credit.netting_sets[0], .05)},
    })
    calendar.addHoliday(holiday)
    try:
        assert quantlib_runtime_identity() != original_runtime
        # Same source, but cold native marks have genuinely changed.
        other_paths, other_exposure, _ = native_cross_currency.run_cross_currency_lgm(request)
        assert other_exposure != base.exposure
        if selected_calendar == "index_fixing":
            assert other_paths.grid.calendar_dates != base.paths.grid.calendar_dates
        with pytest.raises(ValueError, match="QuantLib runtime changed"):
            incremental.assert_credit_only_source(base, replace(request, credit=changed_credit))
        with pytest.raises(ValueError, match="QuantLib runtime changed"):
            incremental.rerun_credit_only_xva(base, credit=changed_credit)
        with pytest.raises(ValueError, match="QuantLib runtime changed"):
            incremental.rerun_credit_only_xva(base, credit=request.credit)
        # A fresh generation can bind this actual environment, instead of
        # silently applying its credit to unrelated stale marks.
        fresh = incremental.prepare_credit_only_xva(replace(request, credit=changed_credit))
        assert fresh.receipt.quantlib_runtime_identity != original_runtime
        assert fresh.receipt.valuation_source_digest == base.receipt.valuation_source_digest
        assert fresh.receipt.generation_id != base.receipt.generation_id
        assert fresh.exposure == other_exposure
    finally:
        calendar.removeHoliday(holiday)
    assert quantlib_runtime_identity() == original_runtime
    result = incremental.rerun_credit_only_xva(base, credit=changed_credit)
    assert result.receipt.quantlib_runtime_identity == original_runtime
    _assert_cold_parity(result, base)
    with pytest.raises(ValueError, match="QuantLib runtime changed"):
        incremental.rerun_credit_only_xva(fresh, credit=changed_credit)


def test_quantlib_runtime_drift_during_prepare_or_credit_integration_cannot_publish(monkeypatch):
    import QuantLib as ql
    from ingot.conventions.calendars import resolve_calendar
    from ingot.conventions.runtime import quantlib_runtime_identity

    request = _request()
    initial = quantlib_runtime_identity()
    base = incremental.prepare_credit_only_xva(request)
    calendar = resolve_calendar(request.portfolio.trades[0].legs[0].calendar)
    holiday = ql.Date(2, 4, 2025)
    assert calendar.isBusinessDay(holiday) and holiday not in calendar.removedHolidays()
    run = incremental.run_cross_currency_lgm
    compute = incremental.compute_cva_dva

    def after_run(*args, **kwargs):
        actual = run(*args, **kwargs)
        calendar.addHoliday(holiday)
        return actual

    def after_credit(*args, **kwargs):
        actual = compute(*args, **kwargs)
        calendar.addHoliday(holiday)
        return actual

    changed_credit = _changed_credit(request.credit, {"net": {"counterparty_recovery": .25}})
    for attribute, injected, operation in (
        ("run_cross_currency_lgm", after_run,
         lambda: incremental.prepare_credit_only_xva(request)),
        ("compute_cva_dva", after_credit,
         lambda: incremental.rerun_credit_only_xva(base, credit=changed_credit)),
    ):
        try:
            with monkeypatch.context() as context:
                context.setattr(incremental, attribute, injected)
                with pytest.raises(ValueError, match="QuantLib runtime changed"):
                    operation()
        finally:
            calendar.removeHoliday(holiday)
        assert quantlib_runtime_identity() == initial
        assert base.receipt.generation == 0
        assert base.request.credit == request.credit
    restored = incremental.rerun_credit_only_xva(base, credit=changed_credit)
    _assert_cold_parity(restored, base)


def test_quantlib_valuation_setting_drift_rejects_noop():
    import QuantLib as ql
    from ingot.conventions.runtime import quantlib_runtime_identity

    base = incremental.prepare_credit_only_xva(_request())
    settings = ql.Settings.instance()
    previous = settings.includeReferenceDateEvents
    before = quantlib_runtime_identity()
    try:
        settings.includeReferenceDateEvents = not previous
        assert quantlib_runtime_identity() != before
        with pytest.raises(ValueError, match="QuantLib runtime changed"):
            incremental.rerun_credit_only_xva(base, credit=base.request.credit)
    finally:
        settings.includeReferenceDateEvents = previous
    assert quantlib_runtime_identity() == before
    assert incremental.rerun_credit_only_xva(base, credit=base.request.credit) is base
