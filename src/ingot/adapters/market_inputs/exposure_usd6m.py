"""Pinned Exposure USD6M projection closure and tenor-basis helper diagnostic.

The USD6M projection curve uses USD1D discounting and the independent USD3M
projection. The receive leg compounds two 3M fixings per 6M payment and adds
the quoted spread *outside* the compound product, as configured by QuantExt.
This builder never consumes saved ORE curves or valuation output.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from types import SimpleNamespace

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_usd import (ExposureUsdClosure, ExposureUsdSources,
    build_exposure_usd_closure, _PINNED_SHA256, _period, _date,
    _usd_curve_economic_signature)
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.conventions.indices import resolve_index
from ingot.market_types import SelectedCurveSpec
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.tenor_basis import prepare_tenor_basis_quote, tenor_basis_helper_cashflows
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.market_builders.root_finding import solve_discount_pillar_ore_style


class ExposureUsd6mSourceError(ValueError):
    pass


@dataclass(frozen=True)
class ExposureUsd6mPillar:
    kind: str
    key: str
    quote: float
    maturity: date
    implied_quote: float
    residual: float


@dataclass(frozen=True)
class ExposureUsd6mClosure:
    asof: date
    usd6m: ql.YieldTermStructure
    usd1d: ql.YieldTermStructure
    usd3m: ql.YieldTermStructure
    pillars: tuple[ExposureUsd6mPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    quote_key_sha256: str
    scope: str = 'pinned_raw_USD6M_projection_helper_diagnostic'
    cashflows: tuple[RateHelperCashflowGroup, ...] = ()


def _validate(sources: ExposureUsdSources) -> tuple[SelectedCurveSpec, dict[str, float]]:
    if sources.asof != date(2016,2,5):
        raise ExposureUsd6mSourceError('only pinned 2016-02-05 Exposure date is supported')
    for role, digest in _PINNED_SHA256.items():
        if sha256(getattr(sources,role).read_bytes()).hexdigest() != digest:
            raise ExposureUsd6mSourceError(f'{role} differs from pinned Exposure input')
    request = SimpleNamespace(curve_config_file=sources.curveconfig,
                              conventions_file=sources.conventions)
    spec = resolve_curve_specs(request, {"USD6M"})["USD6M"]
    segments = {segment.segment_type: segment for segment in spec.helper_segments}
    if (spec.currency != "USD" or spec.discount_curve_id is None
            or len(segments) != len(spec.helper_segments)
            or set(segments) != {"Deposit", "FRA", "Tenor Basis Swap"}):
        raise ExposureUsd6mSourceError("selected projection and discount roles are unsupported")
    basis_segment = segments["Tenor Basis Swap"]
    required_curve_ids = {spec.curve_id, spec.discount_curve_id,
                          basis_segment.projection_curve_pay,
                          basis_segment.projection_curve_receive}
    if None in required_curve_ids:
        raise ExposureUsd6mSourceError("selected tenor-basis dependency is missing")
    specs = resolve_curve_specs(request, required_curve_ids)
    if any(specs[curve_id].currency != spec.currency for curve_id in required_curve_ids):
        raise ExposureUsd6mSourceError("selected projection dependencies have mismatched currency")
    if any(segments[kind].projection_curve != spec.curve_id for kind in ("Deposit", "FRA")):
        raise ExposureUsd6mSourceError("short helper segments do not project on their selected curve")
    terms = basis_segment.tenor_basis
    if (terms is None or basis_segment.projection_curve_pay != spec.curve_id
            or basis_segment.projection_curve_receive == spec.curve_id
            or not terms.spread_on_receive or terms.include_spread
            or terms.subperiod_coupon_type.strip().lower() != "compounding"):
        raise ExposureUsd6mSourceError("selected tenor-basis recipe is outside supported economics")
    pay_index = resolve_index(terms.pay_index)
    receive_index = resolve_index(terms.receive_index)
    receive_frequency = _period(terms.receive_frequency)
    if (pay_index.currency != spec.currency or receive_index.currency != spec.currency
            or pay_index.overnight or receive_index.overnight
            or receive_frequency < ql.Period(receive_index.tenor)):
        raise ExposureUsd6mSourceError("selected tenor-basis index or frequency is unsupported")
    required = {item.quote_id for item in spec.quote_specs}
    quotes = {}
    for line in sources.market.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] in required:
            if fields[0] != '20160205' or fields[1] in quotes:
                raise ExposureUsd6mSourceError(f'duplicate or wrong-dated {fields[1]}')
            quotes[fields[1]] = float(fields[2])
    if quotes.keys() != required or not all(isfinite(v) and abs(v)<1 for v in quotes.values()):
        raise ExposureUsd6mSourceError('USD6M market quote set is incomplete or invalid')
    return spec, quotes


def _curve(days: list[ql.Date], dfs: list[float]) -> ql.YieldTermStructure:
    return DiscountCurveNodes.from_quantlib(days, dfs).to_quantlib(ql.Actual365Fixed())


def _solve_native_discount_pillar(
    fair_quote_from_log_discount, dates: list[ql.Date], discounts: list[float],
    maturity: ql.Date,
) -> tuple[float, float]:
    """Use ORE's pinned local Discount-trait guess, bracket, and first solver.

    ORE's QuantExt IterativeBootstrap uses a Brent solve on discount factors
    with 1e-12 accuracy for this local LogLinear curve. Its Discount traits
    extrapolate the prior zero rate for the guess and bound the next node by
    +/- 100% continuous rates. The market recipe is frozen by ``_validate``;
    these are source-level bootstrap rules, not fixture node values.
    """
    root_discount, residual = solve_discount_pillar_ore_style(
        lambda discount: fair_quote_from_log_discount(log(discount)),
        dates, discounts, maturity)
    return log(root_discount), residual


def build_exposure_usd6m_closure(
    sources: ExposureUsdSources, *, base: ExposureUsdClosure | None = None,
    usd3m: ql.YieldTermStructure | None = None,
    capture_cashflows: bool = False,
) -> ExposureUsd6mClosure:
    """Bootstrap the source-selected USD6M deposit/FRA/basis recipe."""
    spec, quotes = _validate(sources)
    if base is not None:
        _assert_source_dependencies(sources, base)
    # Public callers may supply self-consistent but forged labels/curve nodes;
    # retain independent rebuilding and comparison for that boundary.
    source_curves = build_exposure_usd_closure(sources)
    base = source_curves if base is None else base
    source_signatures = dict(source_curves.curve_economic_signatures)
    if (_usd_curve_economic_signature(base.usd1d) != source_signatures["USD1D"]
            or _usd_curve_economic_signature(base.usd3m) != source_signatures["USD3M"]):
        raise ExposureUsd6mSourceError(
            "shared USD dependency curve economics differ from raw source-built curves")
    return _build_with_verified_dependencies(sources, spec, quotes, base, usd3m,
                                             capture_cashflows=capture_cashflows)


def _assert_source_dependencies(sources: ExposureUsdSources, base: ExposureUsdClosure) -> None:
    expected_hashes = {
        name: sha256(getattr(sources, name).read_bytes()).hexdigest()
        for name in ("curveconfig", "conventions", "market")
    }
    if (base.asof != sources.asof or dict(base.source_sha256) != expected_hashes
            or base.usd1d.referenceDate() != ql.Date.from_date(sources.asof)
            or base.usd3m.referenceDate() != ql.Date.from_date(sources.asof)):
        raise ExposureUsd6mSourceError("shared USD dependency closure differs from selected sources")
    base.assert_source_curves_unchanged()


def _build_exposure_usd6m_from_source(sources: ExposureUsdSources, base: ExposureUsdClosure,
                                       usd3m: ql.YieldTermStructure) -> ExposureUsd6mClosure:
    """Reuse dependencies just built by the internal source-market selection.

    Unlike the public boundary, this call has no caller-selected base closure:
    the market assembly owns the validated worker result in the same run.
    """
    spec, quotes = _validate(sources)
    _assert_source_dependencies(sources, base)
    return _build_with_verified_dependencies(sources, spec, quotes, base, usd3m)


def _build_with_verified_dependencies(
    sources: ExposureUsdSources, spec: SelectedCurveSpec, quotes: dict[str, float],
    base: ExposureUsdClosure, usd3m: ql.YieldTermStructure | None,
    *, capture_cashflows: bool = False,
) -> ExposureUsd6mClosure:
    selected_usd3m = base.usd3m if usd3m is None else usd3m
    if (_usd_curve_economic_signature(selected_usd3m)
            != dict(base.curve_economic_signatures)["USD3M"]):
        raise ExposureUsd6mSourceError("selected USD3M dependency differs from the configured base curve")
    segments = {segment.segment_type: segment for segment in spec.helper_segments}
    basis_segment = segments["Tenor Basis Swap"]
    terms = basis_segment.tenor_basis
    assert terms is not None
    if spec.discount_curve_id != "USD1D" or basis_segment.projection_curve_receive != "USD3M":
        raise ExposureUsd6mSourceError(
            "selected USD6M dependency names are not represented by this bounded closure")
    if base.asof != sources.asof:
        raise ExposureUsd6mSourceError("USD dependency curves have a different as-of date")
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    asof = ql.Date.from_date(sources.asof)
    try:
        settings.evaluationDate = asof
        ql.IborCoupon.createAtParCoupons()
        short = build_ore_helper_curve(
            asof=sources.asof, curve_id=spec.curve_id,
            curve_config_file=sources.curveconfig,
            conventions_file=sources.conventions, market_file=sources.market,
            dependency_curves={spec.discount_curve_id: base.usd1d},
            segment_types=("Deposit", "FRA"), capture_cashflows=capture_cashflows)
        dates = list(short.curve.dates())
        dfs = [float(short.curve.discount(day)) for day in dates]
        short_segment_by_quote = {
            quote_id: segment.segment_type
            for segment in segments.values()
            for quote_id in segment.quote_ids
        }
        pillars = [ExposureUsd6mPillar(
            short_segment_by_quote[item.quote_key], item.quote_key,
            item.quote, item.maturity, item.implied_quote, item.residual)
            for item in short.pillars]
        for key in basis_segment.quote_ids:
            quote_spec = next(item for item in spec.quote_specs if item.quote_id == key)
            tenor = _period(quote_spec.tenor)
            # Each new log-DF node is placed at the adjusted swap maturity.
            # This reproduces the configured quote cashflows, but the pinned
            # QuantExt helper may choose a later latest-relevant-date pillar;
            # native off-pillar curve equality is not asserted here.
            prepared = prepare_tenor_basis_quote(
                tenor, _curve(dates, dfs), selected_usd3m, base.usd1d, asof,
                terms, spec.index_overrides)
            maturity = prepared.maturity
            if maturity <= dates[-1]:
                raise ExposureUsd6mSourceError('basis pillar dates do not increase')
            def fair(log_df: float) -> float:
                return prepared.implied_quote(
                    _curve(dates + [maturity], dfs + [exp(log_df)]))
            try:
                solved, _ = _solve_native_discount_pillar(
                    lambda log_df: fair(log_df) - quotes[key], dates, dfs, maturity)
            except (ValueError, RuntimeError) as exc:
                raise ExposureUsd6mSourceError(
                    f'basis quote {key} has no bracketed DF root') from exc
            implied = fair(solved)
            dates.append(maturity)
            dfs.append(exp(solved))
            pillars.append(ExposureUsd6mPillar(
                basis_segment.segment_type, key, quotes[key], _date(maturity),
                implied, implied - quotes[key]))
        curve = _curve(dates,dfs)
        maximum = max(abs(x.residual) for x in pillars)
        if maximum > 1e-9:
            raise ExposureUsd6mSourceError(f'USD6M source quotes do not reprice: {maximum:g}')
        hashes = tuple((role,sha256(getattr(sources,role).read_bytes()).hexdigest())
                       for role in ('curveconfig','conventions','market'))
        key_hash = sha256('\n'.join(x.key for x in pillars).encode()).hexdigest()
        cashflows = short.cashflows
        if capture_cashflows:
            cashflows += tuple(tenor_basis_helper_cashflows(
                spec.curve_id, key, quotes[key],
                _period(next(item.tenor for item in spec.quote_specs if item.quote_id == key)),
                curve, selected_usd3m, base.usd1d, asof, terms,
                spec.index_overrides) for key in basis_segment.quote_ids)
        return ExposureUsd6mClosure(sources.asof,curve,base.usd1d,selected_usd3m,
                                    tuple(pillars),hashes,key_hash,cashflows=cashflows)
    finally:
        settings.evaluationDate = old_date
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
