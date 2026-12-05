"""Raw EUR zero and named-index quote sensitivity with real cached bootstrap."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date
from math import isfinite
from types import MappingProxyType

from ingot.domain import Swap
from ingot.market_builders.ibor import IborQuote, SUPPORTED, build_ibor_snapshot
from ingot.market_graph import (DependencyEdge, DependencyNode, MarketBuildCache,
                                MarketDependencyGraph)
from ingot.market_graph.eur_curve import build_eur_discount_snapshot
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import QuoteKey, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.orchestration import (RepricedFactor, RepricedScenario,
                                            RepricingResult, euribor_swap_pricer)
from ingot.sensitivity.resolver import ResolvedShift, UnsupportedSensitivityError


def euribor_dual_curve_swap_pricer(trade: Swap):
    """Reprice the existing bounded vanilla swap on each rebuilt projection."""
    def price(discount, projection, spots):
        return euribor_swap_pricer(trade, projection)(discount, spots)
    return price


def reprice_raw_dual_curve(*, asof: date, shifts: Sequence[ResolvedShift],
                           base_quotes: Mapping[RiskFactorKey, float],
                           ibor_quotes: Sequence[IborQuote], registry: RiskFactorRegistry,
                           price: Callable[[Mapping, Mapping, Mapping], float],
                           compute_gamma: bool, eur_convention: str = "A365F",
                           discount_extrapolate: bool = False,
                           cache: MarketBuildCache | None = None) -> RepricingResult:
    """Bump raw quotes, rebuild EUR discount and EURIBOR-6M projection, reprice.

    Only QuoteKey sources are accepted. BuiltNodeKey shifts have no conversion
    to raw market rates here. Delta/gamma P&L stay in pricing currency per
    actual source-quote shift, with no par or target-shift conversion.
    """
    specs = tuple(shifts)
    quotes = tuple(ibor_quotes)
    base = dict(base_quotes)
    if (not isinstance(compute_gamma, bool) or not isinstance(discount_extrapolate, bool)
            or not callable(price) or not isinstance(registry, RiskFactorRegistry)
            or not specs or len({s.key for s in specs}) != len(specs)
            or eur_convention not in {"A365F", "A360"}):
        raise UnsupportedSensitivityError("explicit supported dual-curve sensitivity inputs required")
    if (not base or any(not isinstance(k, RiskFactorKey) or isinstance(v, bool)
                        or not isinstance(v, (int, float)) or not isfinite(v) for k, v in base.items())
            or any(k.kind == "FX_SPOT" and v <= 0 for k, v in base.items())):
        raise UnsupportedSensitivityError("finite raw quotes and positive FX spots required")
    if (not quotes or any(not isinstance(q, IborQuote) or q.factor.kind != "INDEX_CURVE"
                          or q.factor.qualifier != "EUR-EURIBOR-6M" for q in quotes)
            or len({q.factor for q in quotes}) != len(quotes)
            or len({q.quote_id for q in quotes}) != len(quotes)):
        raise UnsupportedSensitivityError("unique named EURIBOR-6M quotes required")
    for quote in quotes:
        if quote.rate is not None and (quote.factor not in base or base[quote.factor] != quote.rate):
            raise UnsupportedSensitivityError("raw IBOR quote and semantic base value differ")
        if quote.rate is None and not quote.optional:
            raise UnsupportedSensitivityError("required IBOR quote is absent")
        if quote.rate is None and quote.factor in base:
            raise UnsupportedSensitivityError("omitted optional IBOR helper cannot have a semantic base quote")
    if not any(k.kind == "DISCOUNT_CURVE" and k.qualifier == "EUR" for k in base):
        raise UnsupportedSensitivityError("EUR discount zero quotes required")
    import QuantLib as ql
    named_index = ql.Euribor6M()
    index_history = named_index.timeSeries()
    asof_ql = ql.Date(asof.day, asof.month, asof.year)
    if any(fixing_date <= asof_ql and named_index.hasHistoricalFixing(fixing_date)
           for fixing_date in index_history.dates()):
        raise UnsupportedSensitivityError("ambient EURIBOR fixing history on or before asof is unsupported")
    active_index_factors = {q.factor for q in quotes if q.rate is not None}
    if any(k.kind not in {"DISCOUNT_CURVE", "INDEX_CURVE", "FX_SPOT"} or
           (k.kind == "INDEX_CURVE" and k not in active_index_factors) or
           (k.kind == "DISCOUNT_CURVE" and k.qualifier != "EUR") for k in base):
        raise UnsupportedSensitivityError("unsupported raw factor in base quote set")
    actual: dict[RiskFactorKey, float] = {}
    for spec in specs:
        if (spec.key not in base or
                (spec.key.kind == "INDEX_CURVE" and spec.key not in active_index_factors)
                or not isinstance(spec.source_key, QuoteKey)
                or (spec.key.kind == "INDEX_CURVE" and spec.representation != "market_rate")
                or spec.kind not in {"absolute", "relative"}
                or spec.scheme not in {"forward", "backward", "central"}
                or registry.resolve(spec.key).source_key != spec.source_key):
            raise UnsupportedSensitivityError("shift must identify an exact raw quote")
        h = spec.size * (base[spec.key] if spec.kind == "relative" else 1.0)
        if not isfinite(h) or h <= 0:
            raise UnsupportedSensitivityError("actual raw quote shift must be positive and finite")
        if spec.key.kind == "FX_SPOT" and (not isfinite(base[spec.key] + h)
                or ((compute_gamma or spec.scheme != "forward") and base[spec.key] - h <= 0)):
            raise UnsupportedSensitivityError("FX spot bumped quotes must remain positive and finite")
        actual[spec.key] = h
    graph = MarketDependencyGraph((
        DependencyNode("eur_discount", "EUR", "1", "zero-rate-v1",
                       input_keys=("eur_quotes", "eur_convention")),
        DependencyNode("euribor_6m", "EUR-EURIBOR-6M", "1", "named-index-v1",
                       input_keys=("convention", "quotes", "registry_digest", "discount_extrapolate"))),
        (DependencyEdge("eur_discount", "euribor_6m"),))
    plan = graph.build_plan(asof)
    builders = {"eur_discount": build_eur_discount_snapshot,
                "euribor_6m": lambda context: build_ibor_snapshot(context, registry)}
    market_cache = cache if cache is not None else MarketBuildCache()
    scenarios: list[RepricedScenario] = []

    def evaluate(key, direction, values):
        local_quotes = tuple(replace(q, rate=values[q.factor]) if q.rate is not None else q for q in quotes)
        result = market_cache.build(plan, {"eur_quotes": {k: v for k, v in values.items()
                                                         if k.kind == "DISCOUNT_CURVE"},
                                           "eur_convention": eur_convention,
                                           "convention": SUPPORTED["EUR-EURIBOR-6M"],
                                           "quotes": local_quotes, "registry_digest": registry.digest,
                                           "discount_extrapolate": discount_extrapolate}, builders)
        fx = MappingProxyType({k: v for k, v in values.items() if k.kind == "FX_SPOT"})
        npv = float(price(result.values["eur_discount"], result.values["euribor_6m"], fx))
        if not isfinite(npv):
            raise ValueError("raw sensitivity pricer returned non-finite NPV")
        scenarios.append(RepricedScenario(key, direction, npv,
                         stable_digest((result.semantic_fingerprint, fx)),
                         result.rebuilt_count, result.reused_count))
        return npv

    base_npv = evaluate(None, "base", base)
    factors: list[RepricedFactor] = []
    for spec in specs:
        h = actual[spec.key]
        up = dict(base)
        up[spec.key] += h
        up_npv = evaluate(spec.key, "up", up)
        down_npv = None
        if compute_gamma or spec.scheme != "forward":
            down = dict(base)
            down[spec.key] -= h
            down_npv = evaluate(spec.key, "down", down)
        delta = (up_npv - base_npv if spec.scheme == "forward" else
                 base_npv - down_npv if spec.scheme == "backward" else
                 (up_npv - down_npv) / 2)
        gamma = None if not compute_gamma else up_npv - 2 * base_npv + down_npv
        factors.append(RepricedFactor(spec, h, delta, gamma))
    return RepricingResult(base_npv, tuple(factors), tuple(scenarios))
