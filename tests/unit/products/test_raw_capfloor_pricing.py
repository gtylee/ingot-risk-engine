"""Original Exposure cap/floor pricing diagnostic; saved outputs are not inputs."""
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from ingot.products.raw_capfloor import read_raw_usd_capfloor_case
from ingot.products.raw_capfloor_pricing import _source_fixings, price_original_exposure_capfloors


ORE = Path('/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples/Exposure/Input/ore_capfloor.xml')


@pytest.fixture(scope='module')
def result():
    if not ORE.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    return price_original_exposure_capfloors(ORE)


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
