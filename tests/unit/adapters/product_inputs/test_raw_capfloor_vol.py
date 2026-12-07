"""Original Exposure selectors, source curves, and all selected vol quotes."""
from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
from ingot.adapters.product_inputs.raw_capfloor_vol import build_raw_usd_normal_optionlets


EXPOSURE = Path('/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples')
ORE = EXPOSURE / 'Exposure/Input/ore_capfloor.xml'
OTHER_PIN = Path('/private/tmp/pythonore-e2dff507c/Examples/Input')


@pytest.fixture(scope='module')
def raw():
    if not ORE.exists() or not OTHER_PIN.exists():
        pytest.skip('pinned original Exposure snapshots unavailable')
    case = read_raw_usd_capfloor_case(ORE)
    curves = build_exposure_usd_closure(ExposureUsdSources(
        OTHER_PIN/'curveconfig.xml', OTHER_PIN/'conventions.xml',
        OTHER_PIN/'market_20160205.txt'))
    return case, curves


def test_two_pins_identical_and_all_228_quote_helpers_reprice(raw):
    case, curves = raw
    assert dict(curves.source_sha256) == {
        'curveconfig': case.source_sha256[2],
        'conventions': sha256((EXPOSURE/'Input/conventions.xml').read_bytes()).hexdigest(),
        'market': case.source_sha256[4],
    }
    old_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = ql.Date(5, 12, 2026)
    try:
        result = build_raw_usd_normal_optionlets(case, curves,
                                                  EXPOSURE/'Input/conventions.xml')
        assert len(result.residuals) == 228
        assert len({r.quote_id for r in result.residuals}) == 228
        assert len(result.optionlet_fixing_dates) == 79
        assert result.optionlet_fixing_dates[0] == '2016-05-05'
        assert result.max_abs_unit_pv_residual < 1e-12
        assert result.zero_optionlet_count == 1
        assert result.zero_optionlet_target_unit_pv == pytest.approx(
            7.476721511107065e-30, rel=1e-8)
        assert [(result.optionlet_fixing_dates[i], result.optionlet_strikes[i][j])
                for i, row in enumerate(result.optionlet_volatilities)
                for j, vol in enumerate(row) if vol == 0] == [('2016-05-05', .1)]
        # The corresponding 1Y term-cap price is positive: the zero optionlet
        # comes from a tiny-price QL root shortcut, not an observed zero quote.
        deep_otm = next(r for r in result.residuals
                        if r.expiry == '1Y' and r.strike == .1)
        assert deep_otm.target_unit_pv > 0
        assert result.source == 'pinned_raw_quotes_ql_linear_strip_diagnostic_no_runtime_handle'
        assert ql.Settings.instance().evaluationDate == ql.Date(5, 12, 2026)
    finally:
        ql.Settings.instance().evaluationDate = old_date


def test_mismatched_case_hash_or_curve_date_rejected(raw, tmp_path):
    case, curves = raw
    with pytest.raises(ValueError, match='identical pinned raw sources'):
        build_raw_usd_normal_optionlets(replace(case,
            source_sha256=case.source_sha256[:4] + ('0'*64,) + case.source_sha256[5:]),
            curves, EXPOSURE/'Input/conventions.xml')
    with pytest.raises(ValueError, match='dates must match'):
        build_raw_usd_normal_optionlets(case, replace(curves, asof=date(2016, 2, 8)),
                                         EXPOSURE/'Input/conventions.xml')
    changed = tmp_path/'market_20160205.txt'
    changed.write_bytes(case.source_paths[4].read_bytes() + b'\n# modified input\n')
    paths = case.source_paths[:4] + (changed,) + case.source_paths[5:]
    with pytest.raises(ValueError, match='identical pinned raw sources'):
        build_raw_usd_normal_optionlets(replace(case, source_paths=paths), curves,
                                         EXPOSURE/'Input/conventions.xml')


def test_same_hashes_cannot_hide_swapped_or_changed_curve_nodes(raw):
    case, curves = raw
    with pytest.raises(ValueError, match='USD curve nodes differ from their frozen source-built economics'):
        build_raw_usd_normal_optionlets(case,
            replace(curves, usd1d=curves.usd3m, usd3m=curves.usd1d),
            EXPOSURE/'Input/conventions.xml')
    dates = list(curves.usd3m.dates())
    dfs = list(curves.usd3m.discounts())
    dfs[5] += 1e-8
    changed = ql.DiscountCurve(dates, dfs, ql.Actual365Fixed())
    changed.enableExtrapolation()
    with pytest.raises(ValueError, match='USD curve nodes differ from their frozen source-built economics'):
        build_raw_usd_normal_optionlets(case, replace(curves, usd3m=changed),
                                         EXPOSURE/'Input/conventions.xml')
    log_cubic = ql.LogCubicDiscountCurve(list(curves.usd1d.dates()),
        list(curves.usd1d.discounts()), ql.Actual365Fixed())
    log_cubic.enableExtrapolation()
    assert list(log_cubic.discounts()) == list(curves.usd1d.discounts())
    with pytest.raises(ValueError, match='USD curve nodes differ from their frozen source-built economics'):
        build_raw_usd_normal_optionlets(case, replace(curves, usd1d=log_cubic),
                                         EXPOSURE/'Input/conventions.xml')
