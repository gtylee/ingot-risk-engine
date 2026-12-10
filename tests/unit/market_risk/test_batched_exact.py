"""Independent native point-in-time repricing, not stochastic XVA paths."""
from dataclasses import replace
from datetime import date
from math import exp, fsum

import numpy as np
import pytest

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DatedCurve, FXForward,
    MarketConfiguration, MarketInputs, Portfolio, Swap, SwapLeg,
    ValuationContext, ValuationSettings, run,
)
from ingot.cashflows.schedules import compile_schedule
from ingot.conventions.daycounts import year_fraction
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx_spot import FxSpotQuote
from ingot.market_risk.batched_exact import (
    prepare_batched_exact, reprice_batched_exact,
)
from ingot.risk_factors.native_keys import native_zero_node_factor
from ingot.cashflows.native_swaps import native_swap_schedule

ASOF = date(2025, 1, 2)
NODES = (ASOF, date(2025, 7, 2), date(2026, 9, 7), date(2029, 1, 2))
START, END = date(2024, 10, 2), date(2026, 5, 15)


def _source(at_par=False):
    curves = (
        DatedCurve("USD-discount", "USD", tuple(zip(NODES, (1., .985, .952, .882))), "A365F"),
        DatedCurve("USD-3m", "USD", tuple(zip(NODES, (1., .98, .936, .847))), "A360"),
        DatedCurve("USD-6m", "USD", tuple(zip(NODES, (1., .977, .946, .861))), "A365F"),
        DatedCurve("GBP-discount", "GBP", tuple(zip(NODES, (1., 1.001, .984, .935))), "A360"),
        DatedCurve("EUR-discount", "EUR", tuple(zip(NODES, (1., .99, .97, .91))), "A365F"),
    )
    configuration = MarketConfiguration(
        "mixed-market",
        {"USD": "USD-discount", "GBP": "GBP-discount", "EUR": "EUR-discount"},
        {"USD-LIBOR-3M": "USD-3m", "USD-LIBOR-6M": "USD-6m",
         "GBP-LIBOR-3M": "GBP-discount"},
    )
    history = {}

    def swap(trade_id, currency, index, notional, pay, rate):
        calendar = "US" if currency == "USD" else "UK"
        day_count = "A360" if currency == "USD" else "A365F"
        t = Swap(trade_id, "CP", "NET", (
            SwapLeg(pay, currency, notional, "fixed", START, END, "1Y", calendar,
                    "MF", "MF", "30/360", fixed_rate=rate, first_date=date(2025, 5, 15)),
            SwapLeg(not pay, currency, notional, "float", START, END,
                    index.rsplit("-", 1)[1], calendar, "MF", "MF", day_count,
                    index=index, spread=.0008, fixing_days=2,
                    first_date=date(2025, 2, 3), payment_lag=2),
        ))
        for coupon in compile_schedule(native_swap_schedule(t.legs[1])):
            fixing = coupon.index_dates.fixing_date
            if fixing <= ASOF:
                history[index, fixing] = -.003
        return t

    # Original order intentionally interleaves currencies, offsets and FX.
    a = swap("usd-pay", "USD", "USD-LIBOR-3M", 1_200_000, True, .031)
    b = swap("gbp-pay", "GBP", "GBP-LIBOR-3M", 800_000, True, -.004)
    c = swap("usd-6m", "USD", "USD-LIBOR-6M", 500_000, False, .028)
    almost_offset = swap("usd-offset", "USD", "USD-LIBOR-3M", 1_199_999.95, False, .031)
    fx_eur = FXForward("fx-buy-eur", "CP", "NET", date(2026, 3, 5),
                       "EUR", 710_000, "USD", 775_000)
    fx_gbp = FXForward("fx-buy-usd", "CP", "NET", date(2025, 11, 3),
                       "USD", 590_000, "GBP", 470_000)
    matured = Swap("matured", "CP", "NET", (
        SwapLeg(True, "USD", 200_000, "fixed", date(2023, 1, 2), date(2024, 1, 2),
                "6M", "US", "MF", "MF", "A360", fixed_rate=.03),
    ))
    portfolio = Portfolio((fx_eur, a, b, c, fx_gbp, almost_offset, matured))
    spots = (
        FxSpotQuote("USD", "GBP", .80, "synthetic USD/GBP inverse", ASOF),
        FxSpotQuote("EUR", "USD", 1.10, "synthetic EUR/USD direct", ASOF),
    )
    return dict(
        portfolio=portfolio, context=ValuationContext(ASOF, "USD"),
        market=MarketInputs(ASOF, curves, history, "explicit synthetic closed market"),
        market_configuration=configuration, spots=spots,
        settings=ValuationSettings(use_at_par_coupons_trades=at_par),
    )


def _oracle(source, plan, row):
    """Ordinary QL pricing on rebuilt dated curves; no batch or AAD plan math."""
    values = dict(zip(plan.factor_keys, row, strict=True))
    market = source["market"]
    curves = []
    for curve in market.curves:
        nodes = [(ASOF, 1.)]
        for day, original_df in curve.knots[1:]:
            key = native_zero_node_factor(curve.curve_id, day)
            if key not in values:
                nodes.append((day, original_df))
            else:
                rate = values[key]
                nodes.append((day, exp(-rate * year_fraction(curve.day_count, ASOF, day))))
        curves.append(replace(curve, knots=tuple(nodes)))
    market = replace(market, curves=tuple(curves))
    spots = {frozenset((s.base_currency, s.quote_currency)): s for s in source["spots"]}
    reporting = source["context"].base_currency
    def conversion(ccy):
        if ccy == reporting:
            return 1.
        s = spots[frozenset((ccy, reporting))]
        value = values[s.definition.key]
        return value if s.quote_currency == reporting else 1. / value

    local_trades = {}
    for t in source["portfolio"].trades:
        if isinstance(t, Swap):
            local_trades.setdefault(t.legs[0].currency, []).append(t)
    npvs = {}
    for ccy, swaps in local_trades.items():
        request = AnalyticsRequest(
            ValuationContext(ASOF, ccy), Portfolio(tuple(swaps)), market,
            source["market_configuration"], source["settings"],
            analytics=AnalyticsSelection(pricing=True, cashflows=False),
        )
        npvs.update({t: value * conversion(ccy)
                     for t, value in run(request).pricing.npvs.items()})
    # Independent QuantLib date discounting of the two physical deliveries.
    import QuantLib as ql
    curve_map = {c.curve_id: c for c in curves}
    discount = {}
    for currency, curve_id in source["market_configuration"].discount_curves.items():
        c = curve_map[curve_id]
        dc = ql.Actual360() if c.day_count == "A360" else ql.Actual365Fixed()
        discount[currency] = ql.DiscountCurve(
            [ql.Date.from_date(day) for day, _ in c.knots],
            [df for _, df in c.knots], dc)
        if c.extrapolate:
            discount[currency].enableExtrapolation()
    for trade in source["portfolio"].trades:
        if isinstance(trade, FXForward):
            day = ql.Date.from_date(trade.maturity)
            npvs[trade.trade_id] = (
                trade.bought_amount * conversion(trade.bought_currency)
                * discount[trade.bought_currency].discount(day)
                - trade.sold_amount * conversion(trade.sold_currency)
                * discount[trade.sold_currency].discount(day)
            )
    return np.asarray([npvs[t] for t in plan.trade_ids])


def _rows(plan, n):
    rng = np.random.default_rng(1989)
    base = np.asarray(plan.base_values)
    rates = len(plan.node_times)
    rows = np.repeat(base[None, :], n, axis=0)
    rows[:, :rates] += rng.normal(0., .014, (n, rates))
    rows[:, rates:] *= np.exp(rng.normal(0., .18, (n, len(base)-rates)))
    return rows


@pytest.mark.parametrize("at_par", [False, True])
def test_batched_same_asof_mixed_book_matches_independent_native_oracles(at_par):
    source = _source(at_par)
    plan = prepare_batched_exact(**source)
    scenarios = _rows(plan, 9)
    ids = ("stress", 9, "both", -3, "down", "base-like", "neg", 12, "last")
    scenarios[5] = plan.base_values
    result = reprice_batched_exact(
        plan, ids, plan.factor_keys, scenarios,
        base_id="explicit-original-market", base_values=plan.base_values,
        return_trade_npvs=True, workspace_bytes=32*1024,
    )
    assert result.scenario_ids == ids and result.trade_ids == plan.trade_ids
    assert result.base_id == "explicit-original-market" and result.measure == "P"
    assert result.slab_rows < len(ids)
    assert len(plan.factor_keys) == 17  # 5 physical curves × 3 nodes + 2 oriented spots.
    assert plan.trade_ids == tuple(t.trade_id for t in source["portfolio"].trades)
    expected = np.stack([_oracle(source, plan, row) for row in scenarios])
    # Scenario 5 is explicitly the base market, so its independent oracle
    # valuation is also the independent base result.
    base = expected[5]
    np.testing.assert_allclose(result.trade_npvs.array, expected, atol=5e-7, rtol=1e-12)
    np.testing.assert_allclose(result.base_trade_npvs.array, base, atol=5e-7, rtol=1e-12)
    np.testing.assert_allclose(result.portfolio_npvs.array, expected.sum(1), atol=8e-7, rtol=1e-12)
    np.testing.assert_allclose(result.losses.array, fsum(base)-expected.sum(1), atol=8e-7, rtol=1e-12)
    assert result.trade_npvs.array[5, -1] == 0.
    assert result.losses.array[5] == 0.
    assert result.losses.array[0] != 0.
    # Low-level absolute valuation agrees with the slab engine; the typed
    # batch adapter separately authenticates reporting and factor metadata.
    values = dict(zip(plan.factor_keys, scenarios[0], strict=True))
    callback = plan.evaluate_absolute(values)
    assert callback.npv == result.portfolio_npvs[0]
    assert callback.fingerprint == plan.evaluate_absolute(values).fingerprint
    changed = dict(values)
    changed[plan.factor_keys[0]] += 1e-5
    assert plan.evaluate_absolute(changed).fingerprint != callback.fingerprint

    # Different slab widths cannot change the result's economic/scenario identity.
    wide = reprice_batched_exact(plan, ids, plan.factor_keys, scenarios,
                                base_id=result.base_id, return_trade_npvs=True)
    assert wide.values_sha256 == result.values_sha256
    assert np.array_equal(wide.trade_npvs.array, result.trade_npvs.array)
    assert np.array_equal(wide.portfolio_npvs.array, result.portfolio_npvs.array)
    scenarios[:] = -99.
    assert result.trade_npvs.array[5, -1] == 0.
    assert not result.trade_npvs.array.flags.writeable


def test_exact_batch_rejects_misaligned_axes_invalid_levels_and_budgets():
    plan = prepare_batched_exact(**_source())
    values = _rows(plan, 2)
    ids = ("x", "y")
    def run_batch(**kwargs):
        options = dict(base_id="base")
        options.update(kwargs)
        return reprice_batched_exact(plan, ids, plan.factor_keys, values, **options)
    with pytest.raises(ValueError, match="base IDs"):
        run_batch(base_id="x")
    with pytest.raises(TypeError, match="P measure"):
        run_batch(measure="Q")
    with pytest.raises(ValueError, match="ordered plan axis"):
        reprice_batched_exact(plan, ids, plan.factor_keys[::-1], values, base_id="base")
    with pytest.raises(ValueError, match="external base"):
        run_batch(base_values=values[0])
    with pytest.raises(ValueError, match="float64 matrix"):
        reprice_batched_exact(plan, ids, plan.factor_keys, values.astype(np.float32), base_id="base")
    with pytest.raises(ValueError, match="workspace"):
        run_batch(workspace_bytes=1)
    with pytest.raises(ValueError, match="output"):
        run_batch(return_trade_npvs=True, max_output_bytes=8)
    values[0, -1] = 0.
    with pytest.raises(ValueError, match="FX spots"):
        run_batch()
    values[0, -1] = 1.
    values[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        run_batch()
    values[:] = 1.
    values[0, :len(plan.node_times)] = 1e6
    with pytest.raises(ValueError, match="discount factors"):
        run_batch()
    with pytest.raises(ValueError, match="full physical axis"):
        plan.evaluate_absolute({})


def test_exact_batch_scope_rejects_overnight_ccs_missing_spot_and_curve_horizon():
    source = _source()
    source_missing = dict(source, spots=source["spots"][:1])
    with pytest.raises(ValueError, match="precisely"):
        prepare_batched_exact(**source_missing)
    with pytest.raises(ValueError, match="ambiguous"):
        prepare_batched_exact(**dict(source, spots=(*source["spots"], source["spots"][0])))
    swap = source["portfolio"].trades[1]
    ccs = replace(swap, legs=(swap.legs[0], replace(swap.legs[1], currency="GBP",
                                                    index="GBP-LIBOR-3M")))
    with pytest.raises(UnsupportedAnalyticsError, match="not CCS"):
        prepare_batched_exact(**dict(source, portfolio=Portfolio((ccs,)), spots=()))
    cross_fx = FXForward("other-pair", "CP", "NET", date(2026, 1, 2),
                         "GBP", 100., "EUR", 100.)
    with pytest.raises(UnsupportedAnalyticsError, match="reporting-currency leg"):
        prepare_batched_exact(**dict(source, portfolio=Portfolio((cross_fx,)), spots=()))
    overnight = replace(swap, legs=(swap.legs[0], replace(swap.legs[1], index="USD-SOFR")))
    config = replace(source["market_configuration"],
                     projection_curves={"USD-SOFR": "USD-3m"})
    with pytest.raises(UnsupportedAnalyticsError, match="not overnight"):
        prepare_batched_exact(**dict(source, portfolio=Portfolio((overnight,)), spots=(),
                                    market_configuration=config))
    long_fx = replace(source["portfolio"].trades[0], maturity=date(2031, 1, 2))
    with pytest.raises(ValueError, match="outside selected curve"):
        prepare_batched_exact(**dict(source, portfolio=Portfolio((long_fx,)),
                                    spots=(source["spots"][1],)))


def test_exact_batch_fx_only_and_ordinary_portfolio_result_without_trade_matrix():
    source = _source()
    fx = source["portfolio"].trades[0]
    restricted = dict(source, portfolio=Portfolio((fx,)), spots=(source["spots"][1],))
    plan = prepare_batched_exact(**restricted)
    # Axis contains only selected USD/EUR curves, not unrelated GBP or projections.
    assert len(plan.node_times) == 6 and len(plan.factor_keys) == 7
    rows = _rows(plan, 3)
    result = reprice_batched_exact(
        plan, ("a", "b", "c"), plan.factor_keys, rows, base_id="base")
    assert result.trade_npvs is None
    np.testing.assert_allclose(
        result.portfolio_npvs.array,
        [_oracle(restricted, plan, row)[0] for row in rows],
        rtol=1e-12, atol=5e-7,
    )


def test_all_local_matured_cashflows_stay_zero_without_spot_axis():
    source = _source()
    matured = source["portfolio"].trades[-1]
    restricted = dict(source, portfolio=Portfolio((matured,)), spots=())
    plan = prepare_batched_exact(**restricted)
    assert plan.cashflow_count == 0
    assert len(plan.factor_keys) == len(plan.node_times) == 3
    result = reprice_batched_exact(
        plan, ("first", "last"), plan.factor_keys, _rows(plan, 2),
        base_id="original", return_trade_npvs=True)
    assert result.base_npv == 0.
    assert np.array_equal(result.trade_npvs.array, np.zeros((2, 1)))
    assert np.array_equal(result.losses.array, np.zeros(2))


def test_explicit_source_linear_extrapolation_is_preserved():
    source = _source()
    fx = replace(source["portfolio"].trades[0], maturity=date(2031, 1, 2))
    market = replace(source["market"], curves=tuple(
        replace(c, extrapolate=True) if c.curve_id in ("USD-discount", "EUR-discount") else c
        for c in source["market"].curves))
    restricted = dict(source, portfolio=Portfolio((fx,)), spots=(source["spots"][1],),
                      market=market)
    plan = prepare_batched_exact(**restricted)
    rows = _rows(plan, 5)
    result = reprice_batched_exact(
        plan, tuple(range(5)), plan.factor_keys, rows, base_id="base")
    np.testing.assert_allclose(
        result.portfolio_npvs.array,
        [_oracle(restricted, plan, row)[0] for row in rows],
        atol=5e-7, rtol=1e-12)


def test_selected_raw_quote_recipe_and_missing_fixings_fail_closed():
    from ingot import DepositQuote, NativeCurveRecipe
    source = _source()
    recipe = NativeCurveRecipe(
        "USD-3m", "USD",
        (DepositQuote("USD-dep", .04, "6M", 2, "US", "MF", False, "A360"),),
        day_count="A360",
    )
    market = replace(source["market"], curves=tuple(
        recipe if curve.curve_id == "USD-3m" else curve for curve in source["market"].curves))
    with pytest.raises(UnsupportedAnalyticsError, match="not curve-quote risk.*independent exact callback"):
        prepare_batched_exact(**dict(source, market=market))
    with pytest.raises(ValueError, match="missing required historical fixing"):
        prepare_batched_exact(**dict(source, market=replace(source["market"], fixings={})))
    plan = prepare_batched_exact(**source)
    with pytest.raises(ValueError, match="workspace cannot hold"):
        plan.evaluate_absolute(dict(zip(plan.factor_keys, plan.base_values)), workspace_bytes=1)


def test_scenario_evaluation_never_reenters_contract_or_ql_preparation(monkeypatch):
    plan = prepare_batched_exact(**_source())
    def forbidden(*args, **kwargs):
        raise AssertionError("scenario valuation tried to recompile market or contract")
    monkeypatch.setattr("ingot.market_risk.batched_exact.prepare_swap_npv", forbidden)
    monkeypatch.setattr("ingot.market_risk.batched_exact.prepare_fx_forward_npv", forbidden)
    result = reprice_batched_exact(plan, ("a",), plan.factor_keys,
                                   np.asarray(plan.base_values)[None, :], base_id="base")
    assert result.losses.array[0] == 0.


def _shock_batch(plan, **changes):
    from ingot.market_risk.shocks import MarketShockBatch, ShockAxis

    # Some rate and all spot columns use relative shocks; the rest are
    # absolute decimal-rate changes. First scenario is not the base.
    axes = tuple(ShockAxis(definition, "relative" if j % 2 else "absolute")
                 for j, definition in enumerate(plan.risk_axis.definitions))
    shifts = np.random.default_rng(823).normal(0., .005, (7, len(axes)))
    shifts[3] = 0.
    return MarketShockBatch(**(dict(
        scenario_ids=("stress", "flat-risk", "zero-mass", "base-like", "hedge", "up", "last"),
        axes=axes, shocks=shifts, weights=(1., .5, 0., 1., 2., 5., 4.),
        base_values=dict(zip(plan.factor_keys, plan.base_values, strict=True)),
        base_id="source-market", reporting_currency=plan.reporting_currency,
        provenance="synthetic mixed rate/FX shock source", measure="P",
    ) | changes))


def test_typed_bridge_preserves_full_source_identity_weights_and_bounded_slabs(monkeypatch):
    from ingot.market_risk.batched_bridge import run_batched_market_risk
    from ingot.market_risk.exact_reference import weighted_var_es
    from ingot.market_risk.shocks import MarketShockBatch

    plan = prepare_batched_exact(**_source())
    batch = _shock_batch(plan)
    received = []
    original = MarketShockBatch.scenario_value_matrix

    def bounded(source, indices=None):
        assert indices is not None, "full target matrix materialized"
        received.append(tuple(indices))
        return original(source, indices)

    monkeypatch.setattr(MarketShockBatch, "scenario_value_matrix", bounded)
    result = run_batched_market_risk(plan, batch, (.5, .9, .999), workspace_bytes=16*1024)
    assert len(received) > 1 and tuple(i for slab in received for i in slab) == tuple(range(7))
    assert result.reporting_currency == plan.reporting_currency
    assert result.batch_digest == batch.digest
    assert result.base_id == batch.base_id and result.scenario_ids == batch.scenario_ids
    np.testing.assert_array_equal(result.weights, batch.weights)
    assert result.base == plan.evaluate_absolute(batch.base_values)
    assert tuple(receipt.valuation for receipt in result.scenarios) == tuple(
        plan.evaluate_absolute(batch.scenario_values(i)) for i in range(7))
    assert result.losses[0] != 0. and result.losses[3] == 0.
    assert result.scenarios[2].weight == 0. and result.scenarios[2].valuation.npv != 0.
    assert result.tail_risk == tuple(weighted_var_es(result.losses, batch.weights, c)
                                     for c in (.5, .9, .999))
    # Cross-check the unlabelled low-level exact repricer and independent QL
    # price for one row; the bridge adds typed binding and statistical tails.
    raw = reprice_batched_exact(
        plan, batch.scenario_ids, batch.factor_keys, original(batch),
        base_id=batch.base_id,
    )
    np.testing.assert_array_equal(result.npvs, raw.portfolio_npvs.array)
    np.testing.assert_allclose(result.npvs[0], _oracle(_source(), plan, original(batch)[0]).sum(),
                               atol=8e-7, rtol=1e-12)
    wide = run_batched_market_risk(plan, batch, (.5, .9, .999))
    assert wide.scenarios == result.scenarios and wide.base == result.base
    assert wide.tail_risk == result.tail_risk


def test_typed_bridge_rejects_misdenominated_or_misaligned_source_before_valuation(monkeypatch):
    from ingot.market_risk.batched_bridge import run_batched_market_risk
    from ingot.market_risk.shocks import ShockAxis
    from ingot.risk_factors.types import BuiltNodeKey

    plan = prepare_batched_exact(**_source())
    batch = _shock_batch(plan)

    def forbidden(*args, **kwargs):
        raise AssertionError("misbound source attempted valuation")

    monkeypatch.setattr("ingot.market_risk.batched_bridge._PreparedSlabs", forbidden)
    with pytest.raises(ValueError, match="reporting currency"):
        run_batched_market_risk(plan, replace(batch, reporting_currency="EUR"))
    definition = batch.axes[0].definition
    for edit in (
        {"representation": "discount_factor"}, {"unit": "basis_points"},
        {"currency": "JPY"}, {"domain": "other_node"},
        {"source_key": BuiltNodeKey("different/raw/source")},
    ):
        changed = ShockAxis(replace(definition, **edit), batch.axes[0].shift_kind)
        wrong = replace(batch, axes=(changed, *batch.axes[1:]))
        assert wrong.factor_keys == batch.factor_keys
        with pytest.raises(ValueError, match="physical RiskAxis"):
            run_batched_market_risk(plan, wrong)
    permuted = replace(batch, axes=batch.axes[::-1], shocks=batch.shocks[:, ::-1])
    with pytest.raises(ValueError, match="physical RiskAxis"):
        run_batched_market_risk(plan, permuted)
    bumped = dict(batch.base_values)
    bumped[definition.key] = np.nextafter(bumped[definition.key], np.inf)
    wrong_base = replace(batch, base_values=bumped)
    with pytest.raises(ValueError, match="batch base levels"):
        run_batched_market_risk(plan, wrong_base)
    with pytest.raises(ValueError, match="workspace"):
        run_batched_market_risk(plan, batch, workspace_bytes=1)
    with pytest.raises(ValueError, match="output"):
        run_batched_market_risk(plan, batch, max_output_bytes=8)
    with pytest.raises(ValueError, match="unique"):
        run_batched_market_risk(plan, batch, (.9, .9))


def test_raw_result_snapshots_ordered_metadata_and_rejects_invalid_values():
    plan = prepare_batched_exact(**_source())
    result = reprice_batched_exact(
        plan, ("stress", "base-like"), plan.factor_keys, _rows(plan, 2),
        base_id="base-market",
    )
    ids = list(result.scenario_ids)
    trades = list(result.trade_ids)
    snapshot = replace(result, scenario_ids=ids, trade_ids=trades)
    ids.reverse()
    trades.clear()
    assert snapshot.scenario_ids == result.scenario_ids
    assert snapshot.trade_ids == result.trade_ids
    for edit in ({"reporting_currency": "BPs"}, {"scenario_ids": "xy"},
                 {"trade_ids": "abcdefg"}, {"base_id": " stress "},
                 {"base_npv": True}):
        with pytest.raises(ValueError):
            replace(result, **edit)

    # Typed source geometry is factory-only and cannot be relabelled through
    # the usual dataclass replacement API.
    with pytest.raises(TypeError, match="source-bound"):
        replace(plan, context=ValuationContext(ASOF, "EUR"))


def test_raw_and_typed_batch_boundaries_reject_masked_arrays_before_conversion(monkeypatch):
    """A nested MaskedArray row must never resurrect its masked factor value."""
    from ingot.market_risk.batched_bridge import run_batched_market_risk

    source = _source()
    plan = prepare_batched_exact(**source)
    rows = _rows(plan, 2)
    ids = ("a", "b")
    base_id = "base"
    base = np.asarray(plan.base_values)
    batch = _shock_batch(plan)
    result = reprice_batched_exact(plan, ids, plan.factor_keys, rows, base_id=base_id)
    def forbidden(*args, **kwargs):
        raise AssertionError("invalid masked source attempted valuation")
    monkeypatch.setattr("ingot.market_risk.batched_exact._PreparedSlabs", forbidden)
    monkeypatch.setattr("ingot.market_risk._batched_exact_plan._PreparedSlabs", forbidden)
    monkeypatch.setattr("ingot.market_risk.batched_bridge._PreparedSlabs", forbidden)

    # np.asarray([masked_row, plain_row]) returns a plain float64 array
    # containing the masked row's hidden original value. This reproduced an
    # incorrect, apparently valid PV before the raw boundary guard.
    masked_row = np.ma.array(rows[0], mask=np.arange(len(plan.factor_keys)) == 0)
    assert masked_row.mask[0]
    disguised = [masked_row, rows[1]]
    assert np.asarray(disguised)[0, 0] == rows[0, 0]
    for values in (disguised, [np.ma.array(rows[0], mask=False), rows[1]],
                   np.ma.array(rows, mask=False)):
        with pytest.raises(ValueError, match="scenario levels.*masked arrays"):
            reprice_batched_exact(plan, ids, plan.factor_keys, values, base_id=base_id)
    for masked_base in (np.ma.array(base, mask=False),
                        [np.ma.array(base[0], mask=False), *base[1:]]):
        with pytest.raises(ValueError, match="base levels.*masked arrays"):
            reprice_batched_exact(plan, ids, plan.factor_keys, rows, base_id=base_id,
                                  base_values=masked_base)
    with pytest.raises(ValueError, match="IDs.*masked arrays"):
        reprice_batched_exact(plan, np.ma.array(ids, mask=False), plan.factor_keys, rows,
                              base_id=base_id)
    with pytest.raises(ValueError, match="factor axis.*masked arrays"):
        reprice_batched_exact(plan, ids, np.ma.array(plan.factor_keys, mask=False, dtype=object),
                              rows, base_id=base_id)
    with pytest.raises(ValueError, match="callback levels.*masked arrays"):
        values = dict(zip(plan.factor_keys, base, strict=True))
        values[plan.factor_keys[0]] = np.ma.array(base[0], mask=False)
        plan.evaluate_absolute(values)
    with pytest.raises(ValueError, match="trade IDs.*masked arrays"):
        replace(result, trade_ids=np.ma.array(result.trade_ids, mask=False))
    with pytest.raises(ValueError, match="spot quotes.*masked arrays"):
        prepare_batched_exact(**dict(source, spots=np.ma.array(source["spots"], mask=False, dtype=object)))
    with pytest.raises(ValueError, match="confidence levels.*masked arrays"):
        run_batched_market_risk(plan, batch, np.ma.array([.99], mask=False))
