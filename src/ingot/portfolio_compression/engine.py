"""Opt-in native LGM compression, net-only exposure and separate trade drilldown."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import fsum
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.domain.native_analytics import NativeXvaResult
from ingot.exposure import (
    TradeMarkCube, NettingAssignments, deflate_marks, numeraire_paths_from_scenario,
    aggregate_raw_exposures, aggregate_exposures, compute_cva_dva,
)
from ingot.exposure.array_storage import Float64Array
from ingot.exposure.kernels import ExposureProfiles, DeflatedExposureProfiles
from ingot.native_scenarios import build_native_lgm_market, native_credit_inputs
from ingot.numerical.backend import NumericalBackend
from ingot.portfolio_compression.contracts import CompressedPortfolio, PricingBucket, PricingShapeKey
from ingot.portfolio_compression.request import CompressedAnalyticsRequest
from ingot.portfolio_compression.pricing import price_compressed_net_marks
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.simulation.paths import ScenarioPaths


@dataclass(frozen=True, slots=True)
class NetMarkCube:
    """Explicit netting-set (not trade) axis and raw/deflated float64 values."""

    netting_sets: tuple[str, ...]
    dates: tuple[date, ...]
    path_ids: tuple[int | str, ...]
    currency: str
    clock_id: str
    identity: ScenarioIdentity
    deflated: bool
    values: Float64Array = field(repr=False)

    def __post_init__(self):
        if (not self.netting_sets or len(set(self.netting_sets)) != len(self.netting_sets)
                or self.path_ids != self.identity.path_ids or self.currency != self.identity.measure_currency
                or self.clock_id != self.identity.day_counter or not self.dates
                or self.dates[0] != self.identity.clock_reference_date
                or any(a >= b for a,b in zip(self.dates,self.dates[1:]))
                or type(self.deflated) is not bool):
            raise ValueError("compressed net cube must retain the exact legal/path/date identity")
        object.__setattr__(self, "values", Float64Array.from_values(self.values,
            (len(self.netting_sets), len(self.path_ids), len(self.dates)), name="net-only marks"))


@dataclass(frozen=True, slots=True)
class CompressedTradeDrilldown:
    trade_id: str
    netting_set: str
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    raw_marks: Float64Array = field(repr=False)
    deflated_marks: Float64Array = field(repr=False)

    def __post_init__(self):
        if (not self.trade_id or not self.netting_set or not self.dates
                or self.dates[0] != self.identity.clock_reference_date
                or any(a >= b for a,b in zip(self.dates,self.dates[1:]))):
            raise ValueError("trade drilldown requires the original path and legal trade identity")
        shape = (len(self.identity.path_ids), len(self.dates))
        for name in ("raw_marks", "deflated_marks"):
            object.__setattr__(self, name, Float64Array.from_values(getattr(self,name),shape,name=name))


@dataclass(frozen=True, slots=True)
class CompressedAnalyticsResult:
    """Net-only economic result, never a per-trade native float32 report cube."""

    request: CompressedAnalyticsRequest
    paths: ScenarioPaths = field(repr=False)
    raw_net_cube: NetMarkCube
    deflated_net_cube: NetMarkCube
    profiles: Mapping[str, ExposureProfiles]
    deflated_profiles: Mapping[str, DeflatedExposureProfiles]
    xva: NativeXvaResult
    _source_market: LgmScenarioMarket = field(repr=False, compare=False)
    precision: str = "float64_economic_netting_before_positive_parts"

    def __post_init__(self):
        nets = self.portfolio.netting_sets
        paths = self.paths
        if (self._source_market.paths is not paths
                or any(cube.netting_sets != nets or cube.identity != paths.identity
                       or cube.dates != paths.grid.calendar_dates for cube in
                           (self.raw_net_cube,self.deflated_net_cube))
                or self.raw_net_cube.deflated or not self.deflated_net_cube.deflated
                or set(self.profiles) != set(nets) or set(self.deflated_profiles) != set(nets)
                or set(self.xva.by_netting_set) != set(nets)
                or any(profile.dates != paths.grid.calendar_dates or profile.identity != paths.identity
                       for profile in (*self.profiles.values(), *self.deflated_profiles.values()))
                or self.precision != "float64_economic_netting_before_positive_parts"):
            raise ValueError("compressed net result source and exposure axes differ")
        object.__setattr__(self,"profiles",MappingProxyType(dict(self.profiles)))
        object.__setattr__(self,"deflated_profiles",MappingProxyType(dict(self.deflated_profiles)))

    @property
    def portfolio(self) -> CompressedPortfolio:
        return self.request.portfolio

    @property
    def backend(self) -> str:
        return self.request.backend

    @property
    def npv_by_netting_set(self):
        marks = self.raw_net_cube.values.array
        return MappingProxyType({net: float(marks[i,:,0].mean())
                                 for i,net in enumerate(self.portfolio.netting_sets)})

    @property
    def npv(self):
        return fsum(self.npv_by_netting_set.values())

    def drilldown(self, trade_id: str, *, backend: str | None = None):
        """Price only one audited original source trade on the SAME path grid."""
        return compressed_trade_drilldown(self, trade_id, backend=backend or self.backend)


def _backend(name):
    if name == "numpy":
        return NumericalBackend.numpy()
    if name == "torch-cpu":
        return NumericalBackend.torch("cpu")
    raise ValueError("compressed LGM backend must be numpy or torch-cpu")


def _build_lgm_market(request: CompressedAnalyticsRequest):
    """Simulate on all original event dates, not merely nonzero cashflows."""
    plan, native = request.portfolio, request._native_request
    asof = native.context.asof
    curves = {curve.curve_id: curve.resolve(asof) for curve in native.market.curves}
    market, _samples = build_native_lgm_market(native, plan.market_grid_flows, curves,
        initial_fx_spots={factor.pair: spot.rate for factor,spot in
                          zip(native.model.fx_factors,native.spots,strict=True)},
        additional_payment_dates=plan.fx_payment_dates)
    return market


def _net_profiles(request, market, raw):
    paths = market.paths
    dates, nets, identity = paths.grid.calendar_dates, request.portfolio.netting_sets, paths.identity
    # Internal reuse of established cube/profile kernels with exactly one
    # synthetic row per legal net. These internal row IDs are never exposed
    # as trade IDs, nor used for trade-level reporting/allocation.
    internal = TradeMarkCube(nets, dates, raw, paths.base_currency, paths.grid.model_clock,
                            paths.path_ids, identity)
    assignments = NettingAssignments(nets, nets)
    deflated = deflate_marks(internal, numeraire_paths_from_scenario(paths, paths.measure_currency))
    quantile = request.scenario.pfe_quantile
    profiles = aggregate_raw_exposures(internal, assignments, quantile=quantile)
    dprofiles = aggregate_exposures(deflated, assignments, quantile=quantile)
    credits = native_credit_inputs(request._native_request, dates, paths.grid.model_clock, nets)
    xva = NativeXvaResult({net: compute_cva_dva(dprofiles[net], credits[net]) for net in nets})
    axes = nets, dates, paths.path_ids, paths.base_currency, paths.grid.model_clock, identity
    return CompressedAnalyticsResult(request, paths, NetMarkCube(*axes, False, internal.marks),
        NetMarkCube(*axes, True, deflated.values), profiles, dprofiles, xva, market)


def _execute_lgm(request):
    market = _build_lgm_market(request)
    portfolio = request.portfolio
    raw = price_compressed_net_marks(market, portfolio.pricing_buckets, portfolio.netting_sets,
                                     backend=_backend(request.backend), workspace_bytes=request.workspace_bytes)
    return _net_profiles(request, market, raw)


def execute_compressed(request: CompressedAnalyticsRequest) -> CompressedAnalyticsResult:
    """Execute an explicit model request on a previously compressed portfolio."""
    if not isinstance(request,CompressedAnalyticsRequest):
        raise TypeError("execute_compressed requires a typed CompressedAnalyticsRequest")
    if request.model_kind == "lgm":
        return _execute_lgm(request)
    # Fail closed for future model types unless their exact valuation
    # implementation is deliberately added to the dispatch.
    raise ValueError(f"no compressed analytics implementation for {request.model_kind!r}")


def compressed_trade_drilldown(result: CompressedAnalyticsResult, trade_id: str, *, backend: str = "numpy"):
    """Audit and value one source trade, without changing fixing or scenario IDs."""
    if not isinstance(result, CompressedAnalyticsResult):
        raise TypeError("one resolved compression result required")
    audit = result.portfolio.audit.contributions_for(trade_id)
    trade = next(t for t in result.portfolio.source.portfolio.trades if t.trade_id == trade_id)
    net = trade.netting_set
    groups = {}
    for contribution in audit:
        key = PricingShapeKey.from_contract(result.portfolio.buckets[contribution.bucket_id].key)
        if key.netting_set != net:
            raise ValueError("trade audit maps across legal netting sets")
        constant, slope = groups.setdefault(key, ([], []))
        constant.append(contribution.constant); slope.append(contribution.rate_slope)
    pricing = tuple(PricingBucket(key,fsum(constant),fsum(slope),len(constant))
                    for key,(constant,slope) in groups.items())
    raw = price_compressed_net_marks(result._source_market, pricing, (net,), backend=_backend(backend))[0]
    numeraires = result.paths.numeraires[result.paths.measure_currency].T
    deflated = raw / numeraires
    shape = (len(result.paths.path_ids), len(result.paths.grid.calendar_dates))
    return CompressedTradeDrilldown(trade_id, net, result.paths.grid.calendar_dates,
        result.paths.identity, Float64Array.from_values(raw,shape,name="one trade raw drilldown"),
        Float64Array.from_values(deflated,shape,name="one trade deflated drilldown"))
