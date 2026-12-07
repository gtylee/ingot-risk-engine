from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_usd import (
    ExposureUsdSources, build_exposure_usd_closure,
    _usd_curve_economic_signatures,
)
from ingot.adapters.market_inputs.exposure_usd6m import (
    ExposureUsd6mSourceError, build_exposure_usd6m_closure)
from ingot.market_builders.tenor_basis import fair_tenor_basis_quote
from ingot.adapters.ore_curve_inputs import resolve_curve_specs


INPUT = Path('/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples/Input')
SOURCES = ExposureUsdSources(INPUT/'curveconfig.xml', INPUT/'conventions.xml',
                             INPUT/'market_20160205.txt')


@pytest.fixture(scope='module')
def closure():
    if not SOURCES.curveconfig.exists():
        pytest.skip('pinned Exposure source snapshot unavailable')
    return build_exposure_usd6m_closure(SOURCES)


def test_raw_curve_roles_pillars_and_quote_repricing(closure):
    assert closure.scope == 'pinned_raw_USD6M_projection_helper_diagnostic'
    assert len(closure.pillars) == 21
    assert [p.kind for p in closure.pillars].count('Deposit') == 5
    assert [p.kind for p in closure.pillars].count('FRA') == 2
    assert [p.kind for p in closure.pillars].count('Tenor Basis Swap') == 14
    assert len({p.key for p in closure.pillars}) == 21
    assert max(abs(p.residual) for p in closure.pillars) < 1e-10
    assert all(a.maturity < b.maturity for a,b in zip(closure.pillars,closure.pillars[1:]))
    assert closure.pillars[-1].maturity == date(2046,2,9)
    assert all(p.quote < 0 for p in closure.pillars[7:])  # spread on USD3M receive leg
    assert dict(closure.source_sha256) == {name:sha256(getattr(SOURCES,name).read_bytes()).hexdigest()
                                           for name in ('curveconfig','conventions','market')}
    usd = build_exposure_usd_closure(SOURCES)
    for role in ('usd1d','usd3m'):
        a,b = getattr(closure,role),getattr(usd,role)
        assert tuple(a.dates()) == tuple(b.dates())
        assert tuple(a.discounts()) == pytest.approx(tuple(b.discounts()), abs=0)
    assert closure.usd6m.discount(ql.Date(9,2,2046)) > 0


def test_basis_implied_spread_repriced_from_frozen_curve(closure):
    old = ql.Settings.instance().evaluationDate
    old_mode = ql.IborCoupon.usingAtParCoupons()
    recipe = resolve_curve_specs(
        SimpleNamespace(curve_config_file=SOURCES.curveconfig,
                        conventions_file=SOURCES.conventions), {"USD6M"})["USD6M"]
    terms = next(item for item in recipe.helper_segments
                 if item.segment_type == "Tenor Basis Swap").tenor_basis
    assert terms is not None
    try:
        ql.Settings.instance().evaluationDate = ql.Date(5,2,2016)
        ql.IborCoupon.createAtParCoupons()
        for pillar in closure.pillars[7:]:
            tenor = ql.Period(pillar.key.rsplit('/',1)[1])
            maturity, implied = fair_tenor_basis_quote(
                tenor,closure.usd6m,closure.usd3m,closure.usd1d,
                ql.Date(5,2,2016),terms,recipe.index_overrides)
            assert date(maturity.year(),maturity.month(),maturity.dayOfMonth()) == pillar.maturity
            assert implied == pytest.approx(pillar.quote, abs=1e-10)
    finally:
        ql.Settings.instance().evaluationDate = old
        if old_mode: ql.IborCoupon.createAtParCoupons()
        else: ql.IborCoupon.createIndexedCoupons()


def test_usd6m_recipe_reuses_selected_usd1d_and_usd3m_closure(monkeypatch):
    if not SOURCES.curveconfig.exists():
        pytest.skip('pinned Exposure source snapshot unavailable')
    base = build_exposure_usd_closure(SOURCES)
    import ingot.adapters.market_inputs.exposure_usd6m as usd6m_module
    source_builder = usd6m_module.build_exposure_usd_closure
    source_builds = []

    def independently_rebuild(selected_sources):
        source_builds.append(selected_sources)
        return source_builder(selected_sources)

    def reduce_final_df(curve):
        dates, discounts = list(curve.dates()), list(curve.discounts())
        discounts[-1] *= 0.99
        altered = ql.DiscountCurve(dates, discounts, curve.dayCounter())
        if curve.allowsExtrapolation():
            altered.enableExtrapolation()
        return altered

    monkeypatch.setattr(usd6m_module, 'build_exposure_usd_closure', independently_rebuild)
    reused = usd6m_module.build_exposure_usd6m_closure(
        SOURCES, base=base, usd3m=base.usd3m)
    assert source_builds == [SOURCES]
    assert reused.usd1d is base.usd1d
    assert reused.usd3m is base.usd3m
    for name in ('usd1d', 'usd3m'):
        altered_curves = {
            'usd1d': base.usd1d,
            'usd3m': base.usd3m,
        }
        altered_curves[name] = reduce_final_df(altered_curves[name])
        forged = replace(
            base,
            **{
                'usd1d': altered_curves['usd1d'],
                'usd3m': altered_curves['usd3m'],
                'curve_economic_signatures': _usd_curve_economic_signatures(
                    altered_curves['usd1d'], altered_curves['usd3m']),
            },
        )
        assert forged.curve_economic_signatures == _usd_curve_economic_signatures(
            forged.usd1d, forged.usd3m)
        with pytest.raises(ExposureUsd6mSourceError, match='raw source-built curves'):
            usd6m_module.build_exposure_usd6m_closure(SOURCES, base=forged)
        with pytest.raises(ValueError, match='frozen source-built economics'):
            replace(base, **{name: reduce_final_df(getattr(base, name))})
    with pytest.raises(ExposureUsd6mSourceError, match='selected USD3M dependency differs'):
        usd6m_module.build_exposure_usd6m_closure(
            SOURCES, base=base, usd3m=reduce_final_df(base.usd3m))
    with pytest.raises(ExposureUsd6mSourceError, match='selected USD3M dependency differs'):
        usd6m_module.build_exposure_usd6m_closure(
            SOURCES, base=base, usd3m=base.usd1d)
    stale_hashes = tuple((name, '0' * 64) for name, _ in base.source_sha256)
    with pytest.raises(ExposureUsd6mSourceError, match='shared USD dependency closure differs'):
        usd6m_module.build_exposure_usd6m_closure(
            SOURCES, base=replace(base, source_sha256=stale_hashes))


def test_source_pin_and_date_fail_closed(tmp_path):
    if not SOURCES.curveconfig.exists():
        pytest.skip('pinned Exposure source snapshot unavailable')
    with pytest.raises(ExposureUsd6mSourceError, match='only pinned'):
        build_exposure_usd6m_closure(replace(SOURCES,asof=date(2016,2,8)))
    altered = tmp_path/'curveconfig.xml'
    altered.write_bytes(SOURCES.curveconfig.read_bytes().replace(b'<CurveId>USD6M</CurveId>',
        b'<CurveId>USD6M-CHANGED</CurveId>'))
    with pytest.raises(ExposureUsd6mSourceError, match='curveconfig differs'):
        build_exposure_usd6m_closure(replace(SOURCES,curveconfig=altered))
