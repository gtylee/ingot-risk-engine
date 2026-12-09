"""Native non-EUR incremental curve artifacts, exact cold and QL parity."""
from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from math import isfinite

import pytest
import QuantLib as ql

from ingot import (
    DatedCurve, DepositQuote, SwapRateQuote, NativeCurveRecipe,
    MarketInputs, MarketConfiguration,
)
from ingot.market.native_recipes import resolve_native_curves, resolve_native_curves_incremental
from ingot.market import native_recipes
from ingot.market_graph import MarketBuildCache
from ingot.market_graph.native_curves import NativeCurveArtifact
from ingot.market_graph.types import DependencyCycleError
from ingot.errors import UnsupportedAnalyticsError


ASOF=date(2024,1,3)


def _deposit(key,rate,tenor,calendar):
    return DepositQuote(
        quote_id=key,rate=rate,tenor=tenor,settlement_days=2,
        calendar=calendar,convention="MF",end_of_month=False,day_count="A365F")


def _swap(key,rate,tenor,calendar,index):
    return SwapRateQuote(
        quote_id=key,rate=rate,tenor=tenor,settlement_days=2,calendar=calendar,
        convention="MF",end_of_month=False,fixed_tenor="6M",fixed_day_count="A365F",
        index_name=index,float_convention="MF")


def _market():
    cad_disc=NativeCurveRecipe(
        curve_id="cad-disc",currency="CAD",quotes=(
            _deposit("CAD/deposit/3M",.02,"3M","CAD"),
            _deposit("CAD/deposit/2Y",.027,"2Y","CAD"),
            _deposit("CAD/deposit/6Y",.031,"6Y","CAD")),
        day_count="A365F",discount_curve_id=None,extrapolate=False,use_at_par_coupons=False)
    cad_fwd=NativeCurveRecipe(
        curve_id="cad-fwd",currency="CAD",quotes=(
            _deposit("CAD/proj/3M",.025,"3M","CAD"),
            _swap("CAD/IRS/2Y",.035,"2Y","CAD","CAD-CDOR-3M"),
            _swap("CAD/IRS/5Y",.039,"5Y","CAD","CAD-CDOR-3M")),
        day_count="A360",discount_curve_id="cad-disc",extrapolate=False,use_at_par_coupons=False)
    cad_third=NativeCurveRecipe(
        curve_id="cad-third",currency="CAD",quotes=(
            _deposit("CAD/third/3M",.028,"3M","CAD"),
            _swap("CAD/third/2Y",.038,"2Y","CAD","CAD-CDOR-3M"),
            _swap("CAD/third/4Y",.042,"4Y","CAD","CAD-CDOR-3M")),
        day_count="A365F",discount_curve_id="cad-fwd",extrapolate=False,use_at_par_coupons=False)
    gbp_disc=DatedCurve(
        curve_id="gbp-disc",currency="GBP",
        knots=((ASOF,1.),(date(2026,1,3),.95),(date(2032,1,3),.70)),
        day_count="A365F",extrapolate=False,provenance="independent GBP dated input")
    gbp_fwd=NativeCurveRecipe(
        curve_id="gbp-fwd",currency="GBP",quotes=(
            _deposit("GBP/proj/3M",.034,"3M","UK"),
            _swap("GBP/IRS/2Y",.038,"2Y","UK","GBP-LIBOR-3M"),
            _swap("GBP/IRS/5Y",.041,"5Y","UK","GBP-LIBOR-3M")),
        day_count="A365F",discount_curve_id="gbp-disc",extrapolate=False,use_at_par_coupons=False)
    alt=DatedCurve(
        curve_id="cad-alt",currency="CAD",
        knots=((ASOF,1.),(date(2026,1,3),.955),(date(2032,1,3),.73)),
        day_count="A360",extrapolate=False,provenance="independent CAD fallback")
    # Intentionally reverse recipe dependency order. Cold public ordering
    # must survive the deterministic graph's lexical topological order.
    market=MarketInputs(asof=ASOF,curves=(cad_third,gbp_fwd,cad_fwd,gbp_disc,alt,cad_disc),
                        fixings={},provenance="caller market v1")
    cfg=MarketConfiguration(
        configuration_id="desk",discount_curves={"CAD":"cad-disc","GBP":"gbp-disc"},
        projection_curves={"CAD-CDOR-3M":"cad-fwd","GBP-LIBOR-3M":"gbp-fwd"})
    return market,cfg


def _replace_source(market,key,fn):
    return replace(market,curves=tuple(fn(source) if source.curve_id==key else source
                                        for source in market.curves))


def _change_quote(market,key,index,rate):
    return _replace_source(market,key,lambda source:replace(source,quotes=tuple(
        replace(row,rate=rate) if i==index else row for i,row in enumerate(source.quotes))))


def _rebuilt(result):
    return {record.node_key for record in result.build.records if not record.reused}


def _cold(result,market):
    dated,receipts=resolve_native_curves(market)
    assert tuple(result.built_curves)==tuple(dated)
    assert result.built_curves==dated
    assert result.calibrations==receipts
    assert dict(result.curve_source_identities)=={
        key:value.resolve(market.asof).source_identity for key,value in dated.items()}
    for record in result.build.records:
        artifact=NativeCurveArtifact.from_snapshot(record.value)
        assert artifact.curve==dated[record.node_key]
        assert artifact.source_identity==result.curve_source_identities[record.node_key]
    return dated,receipts


def test_actual_native_builder_counts_noop_and_transitive_quote_dependency_changes(monkeypatch):
    market,cfg=_market()
    impl=native_recipes.build_native_curve
    calls=[]
    def counting(asof,recipe,*,discount_curve=None):
        calls.append(recipe.curve_id)
        return impl(asof,recipe,discount_curve=discount_curve)
    monkeypatch.setattr(native_recipes,"build_native_curve",counting)
    cache=MarketBuildCache(max_entries=32,max_bytes=1_000_000)
    first=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    assert len(calls)==4 and set(calls)=={"cad-disc","cad-fwd","cad-third","gbp-fwd"}
    assert first.build.rebuilt_count==6 and first.build.reused_count==0
    _cold(first,market)
    calls.clear()
    second=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    assert second.build.reused_count==6 and not calls
    assert second.build.semantic_fingerprint==first.build.semantic_fingerprint
    assert second.routing_fingerprint==first.routing_fingerprint

    changed=_change_quote(market,"cad-disc",1,.035)
    result=resolve_native_curves_incremental(changed,cache=cache,market_configuration=cfg)
    assert _rebuilt(result)=={"cad-disc","cad-fwd","cad-third"}
    assert set(calls)==_rebuilt(result) and len(calls)==3
    assert result.build.record("cad-third").prerequisites==("cad-fwd",)
    assert result.built_curves["gbp-fwd"]==first.built_curves["gbp-fwd"]
    assert result.built_curves["cad-disc"].knots!=first.built_curves["cad-disc"].knots
    assert result.built_curves["cad-third"].knots!=first.built_curves["cad-third"].knots
    _cold(result,changed)
    cold_graph=resolve_native_curves_incremental(changed,cache=MarketBuildCache(),market_configuration=cfg)
    assert result.build.semantic_fingerprint==cold_graph.build.semantic_fingerprint
    calls.clear()
    gbp_change=_change_quote(changed,"gbp-fwd",2,.049)
    result2=resolve_native_curves_incremental(gbp_change,cache=cache,market_configuration=cfg)
    assert _rebuilt(result2)=={"gbp-fwd"} and calls==["gbp-fwd"]
    _cold(result2,gbp_change)


def test_role_only_configuration_provenance_and_fixing_scope(monkeypatch):
    market,cfg=_market()
    cache=MarketBuildCache(max_bytes=1_000_000)
    base=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    impl=native_recipes.build_native_curve
    calls=[]
    def count(asof,recipe,*,discount_curve=None):
        calls.append(recipe.curve_id)
        return impl(asof,recipe,discount_curve=discount_curve)
    monkeypatch.setattr(native_recipes,"build_native_curve",count)
    rerouted=MarketConfiguration(configuration_id="rerouted",discount_curves={
        "CAD":"cad-alt","GBP":"gbp-disc"},projection_curves={
            "CAD-CDOR-3M":"cad-third","GBP-LIBOR-3M":"gbp-fwd"})
    provenance=replace(market,provenance="caller market v2")
    routed=resolve_native_curves_incremental(provenance,cache=cache,market_configuration=rerouted)
    assert routed.build.reused_count==6 and not calls
    assert routed.curve_source_identities==base.curve_source_identities
    assert routed.build.semantic_fingerprint==base.build.semantic_fingerprint
    assert routed.build.plan.digest!=base.build.plan.digest
    assert routed.routing_fingerprint!=base.routing_fingerprint
    assert routed.market_provenance=="caller market v2" and routed.configuration_id=="rerouted"
    assert dict(routed.role_bindings)["discount:CAD"]=="cad-alt"

    selected=replace(provenance,fixings={("CAD-CDOR-3M",ASOF):.033})
    result=resolve_native_curves_incremental(selected,cache=cache,market_configuration=rerouted)
    # Current bootstrap forecasts its first coupon and ignores history;
    # selected source fixing invalidation is conservative but transitive.
    assert _rebuilt(result)=={"cad-fwd","cad-third"}
    assert set(calls)==_rebuilt(result)
    assert result.built_curves==routed.built_curves
    _cold(result,selected)
    calls.clear()
    unrelated=replace(selected,fixings={**selected.fixings,("USD-LIBOR-3M",ASOF):.05})
    unrelated_result=resolve_native_curves_incremental(unrelated,cache=cache,market_configuration=rerouted)
    assert unrelated_result.build.reused_count==6 and not calls
    changed_recipe=_replace_source(unrelated,"cad-fwd",lambda source:
        replace(source,use_at_par_coupons=True,discount_curve_id="cad-alt"))
    changed=resolve_native_curves_incremental(changed_recipe,cache=cache,market_configuration=rerouted)
    assert _rebuilt(changed)=={"cad-fwd","cad-third"}
    assert set(calls)==_rebuilt(changed)
    assert changed.calibrations[0].dependency_identity is not None or len(changed.calibrations)>1
    assert changed.build.record("cad-fwd").prerequisites==("cad-alt",)
    _cold(changed,changed_recipe)


def test_actual_ql_calendar_amendment_invalidates_selected_geometry_without_stale_cache():
    market,cfg=_market()
    cache=MarketBuildCache(max_bytes=1_000_000)
    before=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    calendar=ql.Canada()
    tomorrow=ql.Date(5,1,2024)
    assert calendar.isBusinessDay(tomorrow)
    try:
        calendar.addHoliday(tomorrow)
        changed=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
        # Global QL runtime receipt conservatively invalidates every raw
        # quote bootstrap; explicit input nodes remain independent.
        assert _rebuilt(changed)=={"cad-disc","cad-fwd","cad-third","gbp-fwd"}
        assert changed.built_curves["cad-disc"].knots!=before.built_curves["cad-disc"].knots
        _cold(changed,market)
    finally:
        calendar.removeHoliday(tomorrow)
    restored=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    assert restored.build.reused_count==6
    assert restored.built_curves==before.built_curves


def test_native_immutable_snapshot_and_byte_budget_eviction_preserve_cold_outputs():
    market,cfg=_market()
    cache=MarketBuildCache(max_entries=32,max_bytes=1_000_000)
    result=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    snapshot=result.cache_snapshot
    assert snapshot==cache.snapshot()
    assert snapshot.retained_bytes==cache.retained_bytes>0
    with pytest.raises(FrozenInstanceError):
        snapshot.entries=()
    with pytest.raises(TypeError):
        result.built_curves["new"]=result.built_curves["cad-alt"]
    with pytest.raises(FrozenInstanceError):
        result.build.records=()
    rehydrated=MarketBuildCache.from_snapshot(snapshot)
    warm=resolve_native_curves_incremental(market,cache=rehydrated,market_configuration=cfg)
    assert warm.build.reused_count==6 and warm.built_curves==result.built_curves
    assert cache.snapshot()==snapshot
    fork=cache.fork()
    bump=_change_quote(market,"cad-disc",0,.024)
    changed=resolve_native_curves_incremental(bump,cache=fork,market_configuration=cfg)
    assert _rebuilt(changed)=={"cad-disc","cad-fwd","cad-third"}
    assert cache.snapshot()==snapshot
    limit=max(row[3] for row in snapshot.entries)+10
    small=MarketBuildCache(max_entries=32,max_bytes=limit)
    small_result=resolve_native_curves_incremental(market,cache=small,market_configuration=cfg)
    assert small.retained_bytes<=limit and small.evictions>0
    _cold(small_result,market)
    oversize=MarketBuildCache(max_bytes=1)
    huge=resolve_native_curves_incremental(market,cache=oversize,market_configuration=cfg)
    assert huge.built_curves==result.built_curves
    assert oversize.entry_count==oversize.retained_bytes==oversize.evictions==0
    assert resolve_native_curves_incremental(market,cache=oversize,
        market_configuration=cfg).build.rebuilt_count==6


def test_failed_native_bootstrap_and_invalid_graph_leave_exact_cache_transaction_unchanged(monkeypatch):
    market,cfg=_market()
    cache=MarketBuildCache(max_bytes=1_000_000)
    base=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    snapshot=cache.snapshot()
    # The CAD dependency is valid and would build first; the changed GBP
    # deposit implies an impossible discount. Failure must not publish the
    # already rebuilt CAD artifacts or changed hit/eviction recency.
    invalid=_change_quote(_change_quote(market,"cad-disc",0,.024),"gbp-fwd",0,-100.)
    original=native_recipes.build_native_curve
    calls=[]
    def counting(asof,recipe,*,discount_curve=None):
        calls.append(recipe.curve_id)
        return original(asof,recipe,discount_curve=discount_curve)
    monkeypatch.setattr(native_recipes,"build_native_curve",counting)
    with pytest.raises((RuntimeError,ValueError),match="(?i)(root|bootstrap|failed|valid)"):
        resolve_native_curves_incremental(invalid,cache=cache,market_configuration=cfg)
    assert calls==["cad-disc","cad-fwd","cad-third","gbp-fwd"]
    assert cache.snapshot()==snapshot
    missing=_replace_source(market,"cad-fwd",lambda source:replace(source,discount_curve_id="absent"))
    with pytest.raises(ValueError,match="missing"):
        resolve_native_curves_incremental(missing,cache=cache,market_configuration=cfg)
    assert cache.snapshot()==snapshot
    cycle=_replace_source(market,"cad-fwd",lambda source:replace(source,discount_curve_id="cad-third"))
    with pytest.raises(DependencyCycleError,match="cycle"):
        resolve_native_curves_incremental(cycle,cache=cache,market_configuration=cfg)
    assert cache.snapshot()==snapshot
    bad_role=replace(cfg,discount_curves={"CAD":"gbp-disc","GBP":"gbp-disc"})
    with pytest.raises(ValueError,match="discount role"):
        resolve_native_curves_incremental(market,cache=cache,market_configuration=bad_role)
    assert cache.snapshot()==snapshot
    again=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    assert again.build.reused_count==6 and again.built_curves==base.built_curves


def test_cad_curve_nodes_reprice_independently_in_actual_quantlib():
    market,cfg=_market()
    result=resolve_native_curves_incremental(market,cache=MarketBuildCache(),market_configuration=cfg)
    sources={item.curve_id:item for item in market.curves}
    settings=ql.Settings.instance()
    previous_date=settings.evaluationDate
    previous_mode=ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate=ql.Date.from_date(ASOF)
        ql.IborCoupon.createIndexedCoupons()
        calendar=ql.Canada()
        dc=ql.Actual365Fixed()
        discount_helpers=[
            ql.DepositRateHelper(row.rate,ql.Period(row.tenor),2,calendar,ql.ModifiedFollowing,False,dc)
            for row in sources["cad-disc"].quotes]
        discount=ql.PiecewiseLogLinearDiscount(ql.Date.from_date(ASOF),discount_helpers,dc)
        discount.discount(discount_helpers[-1].latestDate())
        projection_helpers=[]
        for row in sources["cad-fwd"].quotes:
            if type(row) is DepositQuote:
                helper=ql.DepositRateHelper(
                    row.rate,ql.Period(row.tenor),2,calendar,ql.ModifiedFollowing,False,dc)
            else:
                helper=ql.SwapRateHelper(
                    row.rate,ql.Period(row.tenor),calendar,ql.Semiannual,ql.ModifiedFollowing,dc,
                    ql.Cdor(ql.Period("3M")),ql.QuoteHandle(),ql.Period(0,ql.Days),
                    ql.YieldTermStructureHandle(discount),2,ql.Pillar.LastRelevantDate,ql.Date(),
                    False,True,ql.ModifiedFollowing)
            projection_helpers.append(helper)
        projection=ql.PiecewiseLogLinearDiscount(
            ql.Date.from_date(ASOF),projection_helpers,ql.Actual360())
        projection.discount(projection_helpers[-1].latestDate())
        for id_,oracle,helpers in (("cad-disc",discount,discount_helpers),
                                    ("cad-fwd",projection,projection_helpers)):
            actual=result.built_curves[id_]
            assert tuple(day for day,_ in actual.knots)==tuple(d.to_date() for d in oracle.dates())
            assert tuple(df for _,df in actual.knots)==pytest.approx(tuple(
                oracle.discount(d) for d in oracle.dates()),abs=1e-12,rel=0.)
            assert max(abs(helper.quoteError()) for helper in helpers)<1e-8
    finally:
        settings.evaluationDate=previous_date
        (ql.IborCoupon.createAtParCoupons if previous_mode else ql.IborCoupon.createIndexedCoupons)()


def test_dated_source_provenance_and_asof_invalidate_exactly():
    market,cfg=_market()
    cache=MarketBuildCache(max_bytes=1_000_000)
    base=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    changed=_replace_source(market,"gbp-disc",lambda source:
        replace(source,provenance="reissued GBP source with identical node values"))
    result=resolve_native_curves_incremental(changed,cache=cache,market_configuration=cfg)
    assert _rebuilt(result)=={"gbp-disc","gbp-fwd"}
    assert result.built_curves["gbp-disc"].knots==base.built_curves["gbp-disc"].knots
    assert result.curve_source_identities["gbp-disc"]!=base.curve_source_identities["gbp-disc"]
    assert result.curve_source_identities["gbp-fwd"]!=base.curve_source_identities["gbp-fwd"]
    _cold(result,changed)
    new_date=ASOF+timedelta(days=1)
    dated=lambda curve: replace(curve,knots=((new_date,1.),*curve.knots[1:]))
    updated=replace(changed,asof=new_date,curves=tuple(
        dated(curve) if type(curve) is DatedCurve else curve for curve in changed.curves))
    shifted=resolve_native_curves_incremental(updated,cache=cache,market_configuration=cfg)
    assert shifted.build.rebuilt_count==6
    assert shifted.build.plan.asof==new_date
    _cold(shifted,updated)


def test_recipe_receipt_must_match_actual_primal_source(monkeypatch):
    market,cfg=_market()
    cache=MarketBuildCache(max_bytes=1_000_000)
    snapshot=cache.snapshot()
    build=native_recipes.build_native_curve
    def stale(asof,recipe,*,discount_curve=None):
        curve,evidence=build(asof,recipe,discount_curve=discount_curve)
        if recipe.curve_id=="cad-disc":
            curve=replace(curve,provenance="stale quote recipe")
            evidence=replace(evidence,source_identity=curve.resolve(asof).source_identity)
        return curve,evidence
    monkeypatch.setattr(native_recipes,"build_native_curve",stale)
    with pytest.raises(ValueError,match="recipe provenance"):
        resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    assert cache.snapshot()==snapshot


def test_recipe_day_count_alias_preserves_cold_materialized_curve():
    market,cfg=_market()
    source=_replace_source(market,"cad-disc",lambda row:replace(row,day_count="ACT/365F"))
    cache=MarketBuildCache()
    built=resolve_native_curves_incremental(source,cache=cache,market_configuration=cfg)
    assert built.built_curves["cad-disc"].day_count=="A365F"
    _cold(built,source)
    warm=resolve_native_curves_incremental(source,cache=cache,market_configuration=cfg)
    assert warm.build.reused_count==6


def test_market_runtime_flags_and_unrelated_primitive_calendar_amendment():
    market,cfg=_market()
    cache=MarketBuildCache(max_bytes=1_000_000)
    before=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    recipes={"cad-disc","cad-fwd","cad-third","gbp-fwd"}
    calendar=ql.UnitedStates(ql.UnitedStates.LiborImpact)
    day=ql.Date(2,ql.April,2025)
    settings=ql.Settings.instance()
    old=settings.enforcesTodaysHistoricFixings
    assert calendar.isBusinessDay(day)
    try:
        calendar.addHoliday(day)
        changed=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
        assert _rebuilt(changed)==recipes
        _cold(changed,market)
        assert resolve_native_curves_incremental(market,cache=cache,
            market_configuration=cfg).build.reused_count==6
    finally:
        calendar.removeHoliday(day)
    assert resolve_native_curves_incremental(market,cache=cache,
        market_configuration=cfg).build.reused_count==6
    try:
        settings.enforcesTodaysHistoricFixings=not old
        changed=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
        assert _rebuilt(changed)==recipes
        _cold(changed,market)
    finally:
        settings.enforcesTodaysHistoricFixings=old
    restored=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    assert restored.build.reused_count==6 and restored.built_curves==before.built_curves


def test_market_runtime_drift_mid_build_rolls_back_all_artifacts(monkeypatch):
    market,cfg=_market()
    cache=MarketBuildCache(max_bytes=1_000_000)
    before=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    snapshot=cache.snapshot()
    build=native_recipes.build_native_curve
    calendar=ql.TARGET()
    day=ql.Date(2,ql.April,2025)
    assert calendar.isBusinessDay(day)

    def drifting(asof,recipe,*,discount_curve=None):
        result=build(asof,recipe,discount_curve=discount_curve)
        if recipe.curve_id=="cad-disc":
            calendar.addHoliday(day)
        return result

    monkeypatch.setattr(native_recipes,"build_native_curve",drifting)
    try:
        changed=_change_quote(market,"cad-disc",0,.024)
        with pytest.raises(UnsupportedAnalyticsError,match="runtime changed"):
            resolve_native_curves_incremental(changed,cache=cache,market_configuration=cfg)
        assert cache.snapshot()==snapshot
    finally:
        calendar.removeHoliday(day)
    restored=resolve_native_curves_incremental(market,cache=cache,market_configuration=cfg)
    assert restored.build.reused_count==6 and restored.built_curves==before.built_curves
