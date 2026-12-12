"""Currency-neutral finite-difference orchestration for resolved risk factors."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from ingot.risk_factors import BuiltNodeKey, QuoteKey, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ScenarioValuation:
    """One rebuilt and priced market state returned by an injected valuation."""

    npv: float
    fingerprint: str
    rebuilt: int = 0
    reused: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.npv, bool) or not isinstance(self.npv, (int, float)) or not isfinite(self.npv):
            raise ValueError("scenario valuation NPV must be finite")
        if not isinstance(self.fingerprint, str) or not self.fingerprint.strip():
            raise ValueError("scenario valuation fingerprint must be non-empty")
        if (isinstance(self.rebuilt, bool) or not isinstance(self.rebuilt, int) or self.rebuilt < 0
                or isinstance(self.reused, bool) or not isinstance(self.reused, int) or self.reused < 0):
            raise ValueError("scenario build counts must be non-negative integers")


@dataclass(frozen=True, slots=True)
class RepricedScenario:
    factors: tuple[RiskFactorKey, ...]
    direction: str
    npv: float
    fingerprint: str
    rebuilt: int
    reused: int


@dataclass(frozen=True, slots=True)
class RepricedFactor:
    shift: ResolvedShift
    actual_shift: float
    target_shift: float
    delta_pnl: float
    gamma_pnl: float | None


@dataclass(frozen=True, slots=True)
class RepricedCrossFactor:
    factors: tuple[RiskFactorKey, RiskFactorKey]
    actual_shifts: tuple[float, float]
    target_shifts: tuple[float, float]
    cross_gamma_pnl: float


@dataclass(frozen=True, slots=True)
class RepricingResult:
    base_npv: float
    factors: tuple[RepricedFactor, ...]
    scenarios: tuple[RepricedScenario, ...]
    valuation_mode: str = "pricing_only_no_model"
    crosses: tuple[RepricedCrossFactor, ...] = ()


def reprice_factor_sensitivities(*, shifts: Sequence[ResolvedShift],
                                base_values: Mapping[RiskFactorKey, float],
                                compute_gamma: bool,
                                evaluate: Callable[[Mapping[RiskFactorKey, float]], ScenarioValuation],
                                cross_pairs: Sequence[tuple[RiskFactorKey, RiskFactorKey]] = (),
                                ) -> RepricingResult:
    """Bump semantic factor values and delegate each state to the bound market.

    The source adapter resolves every factor to its configured ORE role and
    supplies its quote or built-node value. This routine owns only scheme,
    shift, and P&L arithmetic; it has no currency, market graph, XML, or
    product assumptions.
    """
    specs = tuple(shifts)
    base = dict(base_values)
    if (not isinstance(compute_gamma, bool) or not callable(evaluate)
            or not specs or len({shift.key for shift in specs}) != len(specs)):
        raise UnsupportedSensitivityError("explicit gamma flag, valuation and unique resolved shifts required")
    if (not base or any(not isinstance(key, RiskFactorKey) or isinstance(value, bool)
                        or not isinstance(value, (int, float)) or not isfinite(value)
                        for key, value in base.items())):
        raise UnsupportedSensitivityError("finite semantic factor values required")
    if any(key.kind == "FX_SPOT" and value <= 0 for key, value in base.items()):
        raise UnsupportedSensitivityError("FX spot base quotes must be positive")

    actual: dict[RiskFactorKey, float] = {}
    target: dict[RiskFactorKey, float] = {}
    for shift in specs:
        source_supported = isinstance(shift.source_key, QuoteKey) or (
            shift.key.kind in {"DISCOUNT_CURVE", "INDEX_CURVE", "YIELD_CURVE", "DIVIDEND_YIELD", "FX_VOLATILITY",
                               "EQUITY_VOLATILITY", "SURVIVAL_PROBABILITY",
                               "OPTIONLET_VOLATILITY", "SWAPTION_VOLATILITY",
                               "ZERO_INFLATION_CURVE", "YOY_INFLATION_CURVE"}
            and isinstance(shift.source_key, BuiltNodeKey))
        if (shift.key not in base or not source_supported
                or shift.kind not in {"absolute", "relative"}
                or shift.scheme not in {"forward", "backward", "central"}):
            raise UnsupportedSensitivityError("each shift must identify a supported quote or built node")
        size = shift.size * (base[shift.key] if shift.kind == "relative" else 1.0)
        if not isfinite(size) or size <= 0:
            raise UnsupportedSensitivityError("actual factor shift must be positive and finite")
        if shift.key.kind == "FX_SPOT" and (
                not isfinite(base[shift.key] + size)
                or ((compute_gamma or shift.scheme != "forward") and base[shift.key] - size <= 0)):
            raise UnsupportedSensitivityError("bumped FX spot must remain positive and finite")
        actual[shift.key] = size

        target_size = size if shift.target_size is None else float(shift.target_size)
        if not isfinite(target_size) or target_size <= 0:
            raise UnsupportedSensitivityError("target shift must be positive and finite")
        target[shift.key] = target_size

    order = {shift.key: index for index, shift in enumerate(specs)}
    pairs: list[tuple[RiskFactorKey, RiskFactorKey]] = []
    seen_pairs: set[tuple[RiskFactorKey, RiskFactorKey]] = set()
    for pair in cross_pairs:
        if (not isinstance(pair, tuple) or len(pair) != 2 or pair[0] == pair[1]
                or any(key not in order for key in pair)):
            raise UnsupportedSensitivityError("cross pairs must identify two distinct shifted factors")
        normalized = tuple(sorted(pair, key=order.__getitem__))
        if normalized in seen_pairs:
            raise UnsupportedSensitivityError("duplicate cross pair")
        seen_pairs.add(normalized)
        pairs.append(normalized)
    pairs.sort(key=lambda pair: (order[pair[0]], order[pair[1]]))

    scenarios: list[RepricedScenario] = []

    def price(factors: tuple[RiskFactorKey, ...], direction: str,
              quotes: Mapping[RiskFactorKey, float]) -> float:
        valuation = evaluate(MappingProxyType(dict(quotes)))
        if not isinstance(valuation, ScenarioValuation):
            raise TypeError("sensitivity valuation must return ScenarioValuation")
        scenarios.append(RepricedScenario(factors, direction, float(valuation.npv),
                                          valuation.fingerprint, valuation.rebuilt, valuation.reused))
        return float(valuation.npv)

    base_npv = price((), "base", base)
    factors: list[RepricedFactor] = []
    up_npvs: dict[RiskFactorKey, float] = {}
    for shift in specs:
        size = actual[shift.key]
        up = dict(base)
        up[shift.key] += size
        up_npv = price((shift.key,), "up", up)
        up_npvs[shift.key] = up_npv
        down_npv = None
        if compute_gamma or shift.scheme != "forward":
            down = dict(base)
            down[shift.key] -= size
            down_npv = price((shift.key,), "down", down)
        if shift.scheme == "forward":
            delta = up_npv - base_npv
        elif shift.scheme == "backward":
            assert down_npv is not None
            delta = base_npv - down_npv
        else:
            assert down_npv is not None
            delta = (up_npv - down_npv) / 2
        scale = target[shift.key] / size
        gamma = None if not compute_gamma else (up_npv - 2 * base_npv + down_npv) * scale**2
        factors.append(RepricedFactor(shift, size, target[shift.key], delta * scale, gamma))

    crosses: list[RepricedCrossFactor] = []
    for first, second in pairs:
        joint = dict(base)
        joint[first] += actual[first]
        joint[second] += actual[second]
        joint_npv = price((first, second), "joint_up", joint)
        scale_first = target[first] / actual[first]
        scale_second = target[second] / actual[second]
        cross_gamma = joint_npv - up_npvs[first] - up_npvs[second] + base_npv
        crosses.append(RepricedCrossFactor(
            (first, second), (actual[first], actual[second]),
            (target[first], target[second]), cross_gamma * scale_first * scale_second,
        ))
    return RepricingResult(base_npv, tuple(factors), tuple(scenarios), crosses=tuple(crosses))
