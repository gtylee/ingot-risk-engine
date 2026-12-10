"""Actual independently generated ORE-grid fixed-model bilateral XVA parity."""
from datetime import date
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import os
import shutil
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.scenario_inputs.ore_fixed_linear_xva import run_fixed_linear_ore_xva
from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.conventions.registry import IndexConventionRegistry
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.errors import UnsupportedInputError
from examples.ten_currency_fixed_linear_source import prepare_case
from .test_ten_currency_oracle import FIXTURE, ORE


def _hashes(case):
    return {str(p.relative_to(case / 'Input')): sha256(p.read_bytes()).hexdigest()
            for p in (case / 'Input').rglob('*') if p.is_file()}


def _rows(path):
    with path.open() as stream:
        return tuple(csv.DictReader(stream))


def _observations(path):
    raw = path.read_bytes()
    if raw[:2] == b'\x1f\x8b':
        raw = gzip.decompress(raw)
    lines = raw.decode().splitlines()
    keys = tuple((int(kind), name) for kind, name in
                 (line[2:].split(',', 1) for line in lines if line.startswith('# ') and line[2:3].isdigit()))
    return {(int(row['date']), int(row['sample']) + 1, keys[int(row['key'])]): float(row['value'])
            for row in csv.DictReader(line.removeprefix('#') for line in lines if not line.startswith('# '))}


def _cube_rows(path):
    return {(row['#Id'], int(row['DateIndex']), int(row['Sample'])): float(row['Value'])
            for row in _rows(path)}


def test_jpy_index_period_is_not_coupon_forecast_period():
    """Pinned QL couponpricer starts on the fixing calendar, not the joint value calendar."""
    index = ql.JPYLibor(ql.Period('3M'))
    fixing, pay = ql.Date(6, 8, 2020), ql.Date(10, 11, 2020)
    value, end, accrual = ql_ibor_coupon_projection_period(index, fixing, pay,
        fixing_days=index.fixingDays(), at_par=False)
    assert value == ql.Date(10, 8, 2020)
    assert index.valueDate(fixing) == ql.Date(11, 8, 2020)
    assert end == ql.Date(10, 11, 2020)
    assert index.maturityDate(index.valueDate(fixing)) == ql.Date(11, 11, 2020)
    assert accrual == index.dayCounter().yearFraction(value, end)


def test_fixed_source_and_unsupported_active_calibration(tmp_path):
    case = prepare_case(FIXTURE, tmp_path / 'candidate')
    path = case / 'Input/ore.xml'
    source = load_ore_exposure_model(path)
    assert len(source.calibration_inputs) == 19
    assert all(not descriptor.active for descriptor in source.calibration_inputs)
    result = run_fixed_linear_ore_xva(path)
    assert len(result.generated.factor_order) == 19
    assert set(result.xva) == {'CPTY_A', 'CPTY_B'}
    assert len(result.raw_cube.trade_ids) == 19
    assert result.raw_cube.marks.shape == (19, 64, 11)
    sim = case / 'Input/simulation.xml'
    tree = ET.parse(sim)
    flag = tree.find('./CrossAssetModel/InterestRateModels/LGM/Volatility/Calibrate')
    flag.text = 'Y'  # None+active is contradictory and must not be silently accepted.
    tree.write(sim)
    with pytest.raises(UnsupportedInputError, match='Bootstrap or inactive None'):
        load_ore_exposure_model(path)
    flag.text = 'N'
    fx = tree.find('./CrossAssetModel/ForeignExchangeModels/CrossCcyLGM/Sigma/Calibrate')
    fx.text = 'Y'
    tree.write(sim)
    with pytest.raises(UnsupportedInputError, match='FX CalibrationType'):
        load_ore_exposure_model(path)
    fx.text = 'N'
    tree.write(sim)
    csa = case / 'Input/netting.xml'
    tree = ET.parse(csa)
    tree.find('./NettingSet/ActiveCSAFlag').text = 'true'
    tree.write(csa)
    with pytest.raises(UnsupportedInputError, match='inactive CSA'):
        run_fixed_linear_ore_xva(path)


def test_fixed_source_detects_mid_resolution_portfolio_change(tmp_path, monkeypatch):
    from ingot.adapters.scenario_inputs import ore_fixed_linear_xva as adapter

    case = prepare_case(FIXTURE, tmp_path / 'candidate')
    initial_read = adapter.read_request

    def changed_read(*args, **kwargs):
        portfolio = case / 'Input/portfolio.xml'
        # Preserve the economics but change the frozen source receipt after
        # the initial file hashes were captured.
        portfolio.write_bytes(portfolio.read_bytes() + b'\n')
        return initial_read(*args, **kwargs)

    monkeypatch.setattr(adapter, 'read_request', changed_read)
    with pytest.raises(UnsupportedInputError, match='source changed during valuation'):
        adapter.run_fixed_linear_ore_xva(case / 'Input/ore.xml')


@pytest.mark.skipif(os.environ.get('INGOT_NATIVE_ORACLE') != '1', reason='fresh native ORE comparison is opt-in')
@pytest.mark.parametrize('path_count', [64, 2048])
def test_generated_pathwise_xva_parity(tmp_path, path_count):
    if not ORE.is_file():
        pytest.skip('native ORE executable unavailable')
    candidate = prepare_case(FIXTURE, tmp_path / 'candidate', paths=path_count)
    native = tmp_path / 'native'
    shutil.copytree(candidate, native)
    digest = _hashes(candidate)
    assert digest == _hashes(native)
    # Complete the candidate before creating any native outputs. The API accepts only the raw entrypoint.
    result = run_fixed_linear_ore_xva(candidate / 'Input/ore.xml')
    assert not (candidate / 'Output').exists() and not (native / 'Output').exists()
    proc = subprocess.run([str(ORE.resolve()), 'Input/ore.xml'], cwd=native,
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert digest == _hashes(candidate) == _hashes(native)
    out = native / 'Output'
    assert 'ALERT ' not in (out / 'log.txt').read_text()
    market = result.pricing_market
    paths = result.generated.scenarios
    dates, ids = paths.grid.calendar_dates, paths.path_ids
    obs = _observations(out / 'scenariodata.csv.gz')
    assert len(dates) == 11 and len(ids) == path_count
    base = paths.measure_currency
    for pair, generated in paths.fx_spots.items():
        foreign = pair[:3]
        assert pair[3:] == base
        expected = np.array([[obs[d, p + 1, (1, foreign)] for p in ids] for d in range(1, len(dates))])
        np.testing.assert_allclose(generated[1:], expected, rtol=5e-14, atol=0)
    expected = np.array([[obs[d, p + 1, (2, '')] for p in ids] for d in range(1, len(dates))])
    np.testing.assert_allclose(paths.numeraires[base][1:], expected, rtol=5e-14, atol=0)
    # Standalone aggregate index observations at each update. These are the
    # off-grid fixing backfill values, not the pre-fixing coupon forecasts.
    snapshot = load_market_snapshot(read_request(candidate / 'Input/ore.xml', analytic_scope=frozenset({'npv'})))
    registry = IndexConventionRegistry(snapshot.index_overrides)
    for name in market.projection_curves:
        index = registry.make(name)
        for row, day in enumerate(dates[1:], 1):
            fixing = index.fixingCalendar().adjust(ql.Date.from_date(day), ql.Following)
            start = index.valueDate(fixing)
            end = index.maturityDate(start)
            values = market.forward_rate(name, day, start.to_date(), end.to_date(), index.dayCounter().yearFraction(start, end))
            expected = np.array([obs[row, path + 1, (0, name)] for path in ids])
            np.testing.assert_allclose(values, expected, rtol=0, atol=5e-14)
    # All exported curve states, with the documented 8dp CSV rounding bound.
    records = {(row['#Date'], int(row['Scenario'])): row for row in _rows(out / 'scenario_dump.csv')}
    assert set(records) == {(d.isoformat(), p + 1) for d in dates[1:] for p in ids}
    for d in dates[1:]:
        for kind, bindings in (('DiscountCurve', market.discount_curves), ('IndexCurve', market.projection_curves)):
            for name, binding in bindings.items():
                curve = market.conditional_projection_curves[name] if kind == 'IndexCurve' else None
                values = market.moving_curve_discount_nodes(binding.currency, d, curve=curve)[:, 1:]
                exp = np.array([[float(records[d.isoformat(), p + 1][f'{kind}/{name}/{j}'])
                                 for j in range(values.shape[1])] for p in ids])
                np.testing.assert_allclose(values, exp, rtol=0, atol=5.00001e-9)
    # Candidate float32 raw cube and its independently summed, float32 stored net cube.
    actual = _cube_rows(out / 'rawcube.csv')
    marks = result.stored_cube.values.array.astype(float)
    assert len(actual) == len(result.raw_cube.trade_ids) * (path_count * 10 + 1)
    for i, tid in enumerate(result.raw_cube.trade_ids):
        exp = np.array([[actual[tid, 0, 0], *(actual[tid, d, p + 1] for d in range(1, len(dates)))] for p in ids])
        np.testing.assert_allclose(marks[i], exp, rtol=0, atol=5.00001e-5)
    actual = _cube_rows(out / 'netcube.csv')
    assert len(actual) == len(result.profiles) * (path_count * 10 + 1)
    for net, profile in result.profiles.items():
        values = marks[[i for i, name in enumerate(result.assignments.netting_sets) if name == net]].sum(axis=0).astype(np.float32)
        exp = np.array([[actual[net, 0, 0], *(actual[net, d, p + 1] for d in range(1, len(dates)))] for p in ids])
        np.testing.assert_allclose(values, exp, rtol=0, atol=5.00001e-5)
        rows = _rows(out / f'exposure_nettingset_{net}.csv')
        for metric in ('epe', 'ene', 'pfe'):
            # Native report aggregation differs from the stored net float32 cube;
            # tighten the previous .12 CAD external-mark receipt.
            np.testing.assert_allclose(getattr(profile, metric), [float(row[metric.upper()]) for row in rows], rtol=0, atol=.025)
    expected = {row['NettingSetId']: row for row in _rows(out / 'xva.csv') if not row['#TradeId']}
    for net, xva in result.xva.items():
        assert xva.cva == pytest.approx(float(expected[net]['CVA']), rel=0, abs=.0051)
        assert xva.dva == pytest.approx(float(expected[net]['DVA']), rel=0, abs=.0051)
    print('generated parity', path_count, len(actual), {key: (v.cva, v.dva) for key, v in result.xva.items()})
