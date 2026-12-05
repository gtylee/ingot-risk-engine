"""Bounded quote-rebuild sensitivity over immutable EUR curve snapshots."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType

from ingot.market_graph import (DependencyNode, MarketBuildCache, MarketDependencyGraph,
                                build_eur_discount_snapshot)
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import QuoteKey, RiskFactorKey
from ingot.sensitivity.resolver import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class RepricedScenario:
    key: RiskFactorKey | None
    direction: str
    npv: float
    fingerprint: str
    rebuilt: int
    reused: int


@dataclass(frozen=True, slots=True)
class RepricedFactor:
    shift: ResolvedShift
    actual_shift: float
    delta_pnl: float
    gamma_pnl: float | None


@dataclass(frozen=True, slots=True)
class RepricingResult:
    base_npv: float
    factors: tuple[RepricedFactor, ...]
    scenarios: tuple[RepricedScenario, ...]


def reprice_sensitivities(*, asof: date, shifts: Sequence[ResolvedShift],
                          base_quotes: Mapping[RiskFactorKey, float],
                          eur_convention: str,
                          price: Callable[[Mapping[str, object], Mapping[RiskFactorKey, float]], float],
                          compute_gamma: bool,
                          cache: MarketBuildCache | None = None) -> RepricingResult:
    """Rebuild EUR zero quotes; pass oriented FX quote values to a pure pricer.

    The pricing callback receives an immutable EUR curve data snapshot and an
    immutable mapping of FX spots. It must construct disposable runtime objects.
    No model calibration or live QuantLib object enters the cache.
    """
    if not isinstance(compute_gamma, bool) or not callable(price):
        raise ValueError("explicit gamma flag and pricing callback required")
    specs = tuple(shifts)
    if not specs or len({s.key for s in specs}) != len(specs):
        raise ValueError("unique resolved shifts required")
    base = dict(base_quotes)
    if not base or any(not isinstance(k, RiskFactorKey) or isinstance(v, bool)
                       or not isfinite(float(v)) for k, v in base.items()):
        raise ValueError("finite semantic base quotes required")
    for spec in specs:
        if spec.key not in base or spec.kind not in {"absolute", "relative"} or spec.scheme not in {"forward", "backward", "central"}:
            raise UnsupportedSensitivityError("shift key, kind or scheme is unsupported")
        if spec.key.kind not in {"DISCOUNT_CURVE", "FX_SPOT"} or not isinstance(spec.source_key, QuoteKey):
            raise UnsupportedSensitivityError("only raw quote rebuilds are supported")
    curve_quotes = {key: value for key, value in base.items() if key.kind == "DISCOUNT_CURVE"}
    if not curve_quotes or any(key.qualifier != "EUR" for key in curve_quotes):
        raise UnsupportedSensitivityError("one EUR discount quote set is required")
    graph = MarketDependencyGraph((DependencyNode("eur_discount", "EUR", "1", "zero-rate-v1",
                                                  input_keys=("eur_quotes", "eur_convention")),))
    plan = graph.build_plan(asof)
    market_cache = cache if cache is not None else MarketBuildCache()
    scenarios: list[RepricedScenario] = []

    def evaluate(key: RiskFactorKey | None, direction: str, quotes: dict[RiskFactorKey, float]) -> float:
        result = market_cache.build(plan, {"eur_quotes": {k: v for k, v in quotes.items()
                                                         if k.kind == "DISCOUNT_CURVE"},
                                           "eur_convention": eur_convention},
                                    {"eur_discount": build_eur_discount_snapshot})
        fx = MappingProxyType({k: v for k, v in quotes.items() if k.kind == "FX_SPOT"})
        npv = float(price(result.values["eur_discount"], fx))
        if not isfinite(npv):
            raise ValueError("pricing callback returned non-finite NPV")
        fingerprint = stable_digest((result.semantic_fingerprint, fx))
        scenarios.append(RepricedScenario(key, direction, npv, fingerprint,
                                          result.rebuilt_count, result.reused_count))
        return npv

    base_npv = evaluate(None, "base", base)
    factors: list[RepricedFactor] = []
    for spec in specs:
        h = spec.size * (base[spec.key] if spec.kind == "relative" else 1.0)
        if not isfinite(h) or h <= 0:
            raise UnsupportedSensitivityError("actual shift must be positive and finite")
        up = dict(base)
        up[spec.key] += h
        up_npv = evaluate(spec.key, "up", up)
        down_npv = None
        if compute_gamma or spec.scheme != "forward":
            down = dict(base)
            down[spec.key] -= h
            down_npv = evaluate(spec.key, "down", down)
        if spec.scheme == "forward":
            delta = up_npv - base_npv
        elif spec.scheme == "backward":
            assert down_npv is not None
            delta = base_npv - down_npv
        else:
            assert down_npv is not None
            delta = (up_npv - down_npv) / 2
        gamma = None if not compute_gamma else up_npv - 2 * base_npv + down_npv
        factors.append(RepricedFactor(spec, h, delta, gamma))
    return RepricingResult(base_npv, tuple(factors), tuple(scenarios))
