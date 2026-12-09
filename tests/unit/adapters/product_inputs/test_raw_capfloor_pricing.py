"""Original Exposure cap/floor pricing diagnostic; saved outputs are not inputs."""

from tests.fixtures.test_source_roots import NATIVE_EXAMPLES
from tests.fixtures.capfloor_comparisons import (
    assert_capfloor_checkpoint_npvs, capfloor_npv_rounding_atol,
)
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.product_inputs.raw_capfloor_pricing import (
    _source_fixings, price_original_exposure_capfloors,
)


ORE = NATIVE_EXAMPLES / 'Exposure/Input/ore_capfloor.xml'


@pytest.fixture(scope='module')
def source_context():
    if not ORE.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    case = read_raw_usd_capfloor_case(ORE)
    assembly = assemble_exposure_market(ORE, capfloor_case=case)
    return case, assembly


@pytest.fixture(scope='module')
def result(source_context):
    case, assembly = source_context
    return price_original_exposure_capfloors(ORE, case=case, assembly=assembly)


def test_three_original_trades_and_ledger(result):
    assert result.scope.endswith('deterministic_pricing_only')
    assert {trade.trade_id for trade in result.trades} == {'cap_01', 'floor_01', 'collar_02'}
    assert {trade.trade_id: len(trade.rows) for trade in result.trades} == {
        'cap_01': 43, 'floor_01': 43, 'collar_02': 86}
    assert result.max_independent_unit_value_error < 1e-15
    for trade in result.trades:
        assert trade.usd_npv == pytest.approx(sum(row.signed_usd_pv for row in trade.rows), abs=1e-10)
        assert trade.eur_npv == pytest.approx(trade.usd_npv/result.spot_usd_per_eur, abs=1e-10)
        assert trade.rows[0].fixing_source == 'raw_historical_fixing'
        assert trade.rows[0].fixing_date == date(2015, 12, 21)
        assert trade.rows[0].index_rate == pytest.approx(.005931, abs=0)
        assert all(row.usd_in_eur_df > 0 and row.accrual_fraction > 0 for row in trade.rows)
    assert next(t for t in result.trades if t.trade_id == 'cap_01').usd_npv < 0
    assert next(t for t in result.trades if t.trade_id == 'floor_01').usd_npv > 0


def test_at_par_roll_convention_and_settings_restoration(result, source_context):
    case, assembly = source_context
    cap = next(t for t in result.trades if t.trade_id == 'cap_01')
    rolled = next(r for r in cap.rows if r.accrual_end == date(2018, 3, 23))
    assert rolled.fixing_date == date(2017, 12, 21)
    assert rolled.index_rate == pytest.approx(.010916421046252837, abs=1e-14)
    # The plain indexed maturity forecast for this coupon differs at the
    # holiday roll; the original ORE contract uses the at-par coupon rate.
    assert abs(rolled.index_rate - .010966490509412452) > 1e-5
    original_date = ql.Settings.instance().evaluationDate
    original_mode = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = ql.Date(7, 6, 2020)
        ql.IborCoupon.createIndexedCoupons()
        again = price_original_exposure_capfloors(ORE, case=case, assembly=assembly)
        assert [t.usd_npv for t in again.trades] == pytest.approx(
            [t.usd_npv for t in result.trades], abs=1e-10)
        assert ql.Settings.instance().evaluationDate == ql.Date(7, 6, 2020)
        assert not ql.IborCoupon.usingAtParCoupons()
    finally:
        ql.Settings.instance().evaluationDate = original_date
        if original_mode:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def test_historical_six_decimal_npv_comparison_after_source_pricing(result):
    # Saved native report values are evidence only; the pricing path above
    # neither opens nor imports that output. Exact source market and coupon
    # conventions recover the published six-decimal USD columns.
    historical_usd = {'cap_01': -33040.494949, 'floor_01': 17982.499506,
                      'collar_02': 15057.995443}
    for trade in result.trades:
        assert abs(trade.usd_npv - historical_usd[trade.trade_id]) < 5e-7


def test_source_fixing_pin_fails_closed(tmp_path):
    if not ORE.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    case = read_raw_usd_capfloor_case(ORE)
    fake_config = tmp_path/'curveconfig.xml'
    fake_fixing = tmp_path/'fixings_20160205.txt'
    fake_fixing.write_text('2015-12-21 USD-LIBOR-3M 0.006\n')
    paths = list(case.source_paths)
    paths[2] = fake_config
    with pytest.raises(ValueError, match='differs from pinned Exposure input'):
        _source_fixings(replace(case, source_paths=tuple(paths)))


def test_capfloor_pricing_reuses_the_resolved_role_objects(monkeypatch, source_context, result):
    case, assembly = source_context
    import ingot.adapters.ore_exposure_market as market_module

    def unexpected_rebuild(*_args, **_kwargs):
        raise AssertionError('pricing rebuilt a market already present in the assembly')

    monkeypatch.setattr(market_module, 'read_raw_usd_capfloor_case', unexpected_rebuild)
    monkeypatch.setattr(market_module, 'assemble_exposure_market', unexpected_rebuild)
    reused = price_original_exposure_capfloors(ORE, case=case, assembly=assembly)
    assert reused.spot_usd_per_eur == assembly.available_fx_spots['FX/EUR/USD']
    # Exact within-process equality of all optionlet prices, source hashes,
    # and economics verifies reuse without comparing libm's last bits
    # against a different platform.
    assert reused == result
    assert_capfloor_checkpoint_npvs(reused.trades)


def test_capfloor_rounding_budget_accepts_linux_only_at_sub_report_precision():
    from math import ulp

    # Actual CI #8 residuals, with independently computed gross PVs
    # from the original pinned source (43/43/86 optionlets).
    cases = (
        (-33040.494948997621, -33040.49494899786, 33040.49494899762),
        (17982.499505528165, 17982.499505528052, 17982.499505528165),
        (15057.995443469454, 15057.995443469805, 51022.99445452578),
    )
    for expected, linux, gross in cases:
        assert abs(linux - expected) > 1e-10
        assert abs(linux - expected) <= capfloor_npv_rounding_atol(gross)
        assert capfloor_npv_rounding_atol(gross) == 64 * ulp(gross)
    assert capfloor_npv_rounding_atol(1.0) == 1e-10
    assert capfloor_npv_rounding_atol(1e12) == 1e-9
    assert capfloor_npv_rounding_atol(cases[-1][-1]) < 5e-10
