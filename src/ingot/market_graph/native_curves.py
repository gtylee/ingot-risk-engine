"""Typed native inline-curve artifacts on the existing content-addressed DAG."""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date
from types import MappingProxyType
from typing import Mapping

from ingot.domain.validation import _date, _finite, _text
from ingot.conventions.daycounts import day_counter
from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_inputs import DatedCurve, MarketInputs, MarketConfiguration
from ingot.market.native_recipe_types import (
    NativeCurveRecipe, NativeCurveCalibration, SwapRateQuote, native_curve_recipe_provenance,
)
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_graph.cache import BuildResult, MarketBuildCache, MarketCacheSnapshot, stable_digest
from ingot.market_graph.planning import MarketDependencyGraph
from ingot.market_graph.types import DependencyNode, DependencyEdge


_ARTIFACT_SCHEMA = "native-inline-curve-artifact-v1"
_BUILD_VERSION = "native-inline-curve-cache-v1"
_PILLAR_FIELDS = tuple(item.name for item in fields(HelperPillar))


def _pillar_snapshot(row):
    if type(row) is not HelperPillar:
        raise TypeError("native curve evidence requires typed HelperPillar")
    data = {name: getattr(row, name) for name in _PILLAR_FIELDS}
    _text(row.quote_key, "native calibration quote key")
    _date(row.maturity, "native calibration pillar date")
    for name in ("quote", "implied_quote", "residual"):
        _finite(data[name], name)
    components = tuple(tuple(pair) for pair in row.source_quote_components)
    for identity, value in components:
        _text(identity, "source quote identity")
        _finite(value, "source quote component")
    data["source_quote_components"] = components
    for name in ("target_quote", "target_implied_quote"):
        if data[name] is not None:
            _finite(data[name], name)
    if row.target_quote_id is not None:
        _text(row.target_quote_id, "target quote ID")
    return tuple(data[name] for name in _PILLAR_FIELDS)


@dataclass(frozen=True, slots=True)
class NativeCurveArtifact:
    """One immutable calibrated/delivered DatedCurve and its exact receipt.

    The cache's narrow transport is a primitive tuple of explicit fields,
    not a pickled Python object or a live QuantLib curve/helper handle.
    """

    asof: date
    curve: DatedCurve
    calibration: NativeCurveCalibration | None

    def __post_init__(self):
        _date(self.asof, "native artifact asof")
        if type(self.curve) is not DatedCurve:
            raise TypeError("native curve artifact requires exact DatedCurve")
        identity = self.curve.resolve(self.asof).source_identity
        receipt = self.calibration
        if receipt is not None:
            if (type(receipt) is not NativeCurveCalibration or receipt.curve_id != self.curve.curve_id
                    or receipt.source_identity != identity):
                raise ValueError("native calibration receipt differs from its curve artifact")
            pillars = tuple(HelperPillar(*_pillar_snapshot(row)) for row in receipt.pillars)
            object.__setattr__(self, "calibration", NativeCurveCalibration(
                receipt.curve_id, receipt.source_identity, pillars, receipt.dependency_identity))

    @property
    def source_identity(self) -> str:
        return self.curve.resolve(self.asof).source_identity

    def snapshot(self) -> tuple:
        curve = self.curve
        receipt = self.calibration
        return (
            _ARTIFACT_SCHEMA,
            self.asof,
            (curve.curve_id, curve.currency, curve.knots, curve.day_count,
             curve.interpolation, curve.extrapolate, curve.provenance),
            None if receipt is None else (
                receipt.curve_id, receipt.source_identity,
                tuple(_pillar_snapshot(row) for row in receipt.pillars),
                receipt.dependency_identity),
        )

    @classmethod
    def from_snapshot(cls, value: tuple) -> NativeCurveArtifact:
        if not isinstance(value, tuple) or len(value) != 4 or value[0] != _ARTIFACT_SCHEMA:
            raise ValueError("cache entry is not a native inline-curve artifact")
        _, asof, curve, receipt = value
        curve_id, currency, knots, clock, interpolation, extrapolate, provenance = curve
        dated = DatedCurve(curve_id=curve_id, currency=currency, knots=knots,
                           day_count=clock, interpolation=interpolation,
                           extrapolate=extrapolate, provenance=provenance)
        calibration = None
        if receipt is not None:
            calibrated_id, source_identity, pillars, dependency_identity = receipt
            calibration = NativeCurveCalibration(
                curve_id=calibrated_id, source_identity=source_identity,
                pillars=tuple(HelperPillar(**dict(zip(_PILLAR_FIELDS, row, strict=True)))
                              for row in pillars),
                dependency_identity=dependency_identity,
            )
        return cls(asof=asof, curve=dated, calibration=calibration)


@dataclass(frozen=True, slots=True)
class NativeIncrementalCurveResult:
    """Cold-order native outputs plus exact graph/reuse and immutable cache receipts."""

    asof: date
    built_curves: Mapping[str, DatedCurve]
    calibrations: tuple[NativeCurveCalibration, ...]
    build: BuildResult
    cache_snapshot: MarketCacheSnapshot
    configuration_id: str | None
    role_bindings: tuple[tuple[str, str], ...]
    market_provenance: str

    def __post_init__(self):
        _date(self.asof, "native incremental curve asof")
        curves = dict(self.built_curves)
        if set(curves) != set(self.build.values) or any(
                key != curve.curve_id or type(curve) is not DatedCurve for key, curve in curves.items()):
            raise ValueError("incremental native curves must exactly match the graph outputs")
        object.__setattr__(self, "built_curves", MappingProxyType(curves))
        object.__setattr__(self, "calibrations", tuple(self.calibrations))
        object.__setattr__(self, "role_bindings", tuple(tuple(row) for row in self.role_bindings))

    @property
    def curve_source_identities(self) -> Mapping[str, str]:
        return MappingProxyType({key: curve.resolve(self.asof).source_identity
                                 for key, curve in self.built_curves.items()})

    @property
    def routing_fingerprint(self) -> str:
        """Binds current role labels and provenance without rebuilding numerics."""
        return stable_digest((self.configuration_id, self.role_bindings,
                              self.market_provenance, self.build.plan.digest))


def _role_bindings(configuration, sources):
    if configuration is None:
        return ()
    if type(configuration) is not MarketConfiguration:
        raise TypeError("native incremental curve role selection must be MarketConfiguration")
    rows = []
    for ccy, ref in configuration.discount_curves.items():
        if ref not in sources or sources[ref].currency != ccy:
            raise ValueError(f"native discount role {ccy!r} does not match a supplied curve")
        rows.append((f"discount:{ccy}", ref))
    for index, ref in configuration.projection_curves.items():
        if ref not in sources or not index.startswith(sources[ref].currency+"-"):
            raise ValueError(f"native projection role {index!r} does not match a supplied curve")
        rows.append((f"projection:{index}", ref))
    return tuple(sorted(rows))


def _source_key(curve_id):
    return f"native-curve-source:{curve_id}"


def _environment_key(curve_id):
    return f"native-curve-geometry:{curve_id}"


def _selected_fixings(market, recipe):
    # The current inline helper always forecasts today and rejects historical
    # coupon requirements. Conservatively bind supplied history for its named
    # indices; unrelated fixings are not calibration dependencies.
    names = {row.index_name for row in recipe.quotes if type(row) is SwapRateQuote}
    return tuple(sorted((key, value) for key,value in market.fixings.items() if key[0] in names))


def _graph_and_inputs(market, configuration, geometry_receipt, builder_hash, runtime_identity):
    sources = {curve.curve_id: curve for curve in market.curves}
    aliases = _role_bindings(configuration, sources)
    by_curve = {key: [] for key in sources}
    for role, ref in aliases:
        by_curve[ref].extend((role, f"configuration:{configuration.configuration_id}:{role}"))
    edges, nodes, inputs = [], [], {}
    for key, source in sources.items():
        inputs[_source_key(key)] = source
        dependencies = ()
        input_keys = (_source_key(key),)
        if type(source) is NativeCurveRecipe:
            declared = source.discount_curve_id
            if declared is not None:
                if declared not in sources or sources[declared].currency != source.currency:
                    raise ValueError(f"native curve {key!r} has a missing or wrong-currency discount dependency")
                dependencies = (declared,)
                edges.append(DependencyEdge(prerequisite=declared, dependent=key))
            input_keys += (_environment_key(key),)
            # Resolved helper dates/periods are included before looking up a
            # reusable bootstrap. No term structure is retained in any key.
            inputs[_environment_key(key)] = (
                runtime_identity, geometry_receipt(market.asof, source),
                _selected_fixings(market, source))
        elif type(source) is not DatedCurve:
            raise TypeError("incremental native calibration supports exact DatedCurve/NativeCurveRecipe only")
        config = stable_digest((type(source).__name__, key, source.currency,
                                source.day_count, source.extrapolate, dependencies))
        nodes.append(DependencyNode(
            key=key, configuration_key=config, builder_version=_BUILD_VERSION,
            builder_hash=builder_hash, roles=tuple(by_curve[key]), input_keys=input_keys))
    return MarketDependencyGraph(nodes, edges), inputs, aliases


def _cold_order(market):
    """Preserve the public cold resolver's legacy input/wave order."""
    ordered = [curve.curve_id for curve in market.curves if type(curve) is DatedCurve]
    known = set(ordered)
    pending = [curve for curve in market.curves if type(curve) is NativeCurveRecipe]
    while pending:
        ready = [curve for curve in pending
                 if curve.discount_curve_id is None or curve.discount_curve_id in known]
        if not ready:
            raise ValueError("curve recipes have missing or cyclic discount dependencies")
        ready_ids = {curve.curve_id for curve in ready}
        ordered.extend(curve.curve_id for curve in ready)
        known.update(ready_ids)
        pending = [curve for curve in pending if curve.curve_id not in ready_ids]
    return tuple(ordered)


def _build_callback(context, build_curve):
    source = context.inputs[_source_key(context.node.key)]
    if type(source) is DatedCurve:
        artifact = NativeCurveArtifact(asof=context.asof, curve=source, calibration=None)
    else:
        dependency = None
        if source.discount_curve_id is not None:
            upstream = NativeCurveArtifact.from_snapshot(context.prerequisites[source.discount_curve_id])
            dependency = upstream.curve
        curve, receipt = build_curve(context.asof, source, discount_curve=dependency)
        artifact = NativeCurveArtifact(asof=context.asof, curve=curve, calibration=receipt)
    return artifact.snapshot()


def resolve_incremental_native_curve_graph(
    market: MarketInputs, *, cache: MarketBuildCache, market_configuration: MarketConfiguration | None,
    build_curve, geometry_receipt, builder_hash: str,
) -> NativeIncrementalCurveResult:
    """Use one exact per-physical-curve DAG; publish only complete typed outputs."""
    if type(market) is not MarketInputs or not isinstance(cache, MarketBuildCache):
        raise TypeError("incremental native curves require MarketInputs and MarketBuildCache")
    # Explicit dated nodes do not consult mutable QL calendars. For inline
    # quote recipes, bind the conservative shared runtime once per build,
    # including hidden calendar mutations not visible in their public token.
    requires_runtime = any(type(item) is NativeCurveRecipe for item in market.curves)
    runtime_identity = quantlib_runtime_identity() if requires_runtime else None
    graph, inputs, aliases = _graph_and_inputs(
        market, market_configuration, geometry_receipt, builder_hash, runtime_identity)
    plan = graph.build_plan(market.asof)
    # The containing session may stage at a wider granularity. Also protect
    # this standalone API if typed output receipt reconstruction were to fail.
    staged = cache.fork()
    callbacks = {key: lambda context: _build_callback(context, build_curve) for key in plan.order}
    built = staged.build(plan, inputs, callbacks)
    artifacts = {}
    sources = {item.curve_id: item for item in market.curves}
    for record in built.records:
        if stable_digest(record.value) != record.output_hash:
            raise ValueError("native curve cache output identity does not match its immutable payload")
        item = NativeCurveArtifact.from_snapshot(record.value)
        source = sources[record.node_key]
        if item.asof != market.asof or item.curve.curve_id != record.node_key:
            raise ValueError("native curve artifact does not match current graph node")
        if type(source) is DatedCurve:
            if item.curve != source or item.calibration is not None:
                raise ValueError("dated curve artifact differs from supplied exact source")
        else:
            dependency = artifacts.get(source.discount_curve_id)
            expected = dependency.source_identity if dependency is not None else None
            if item.calibration is None or item.calibration.dependency_identity != expected:
                raise ValueError("native curve calibration receipt differs from selected dependency")
            curve = item.curve
            if (curve.currency != source.currency
                    or day_counter(curve.day_count).name() != day_counter(source.day_count).name()
                    or curve.extrapolate != source.extrapolate or curve.interpolation != "LogLinearDiscount"
                    or curve.provenance != native_curve_recipe_provenance(market.asof, source, expected)):
                raise ValueError("native curve artifact differs from current recipe provenance")
        artifacts[record.node_key] = item
    order = _cold_order(market)
    result = NativeIncrementalCurveResult(
        asof=market.asof, built_curves={key: artifacts[key].curve for key in order},
        calibrations=tuple(artifacts[key].calibration for key in order
                           if artifacts[key].calibration is not None),
        build=built, cache_snapshot=staged.snapshot(),
        configuration_id=market_configuration.configuration_id if market_configuration else None,
        role_bindings=aliases, market_provenance=market.provenance)
    if requires_runtime and quantlib_runtime_identity() != runtime_identity:
        raise UnsupportedAnalyticsError(
            "QuantLib runtime changed during market calibration; discard staged artifacts")
    cache._adopt(staged)
    return result


__all__ = ["NativeCurveArtifact", "NativeIncrementalCurveResult", "resolve_incremental_native_curve_graph"]
