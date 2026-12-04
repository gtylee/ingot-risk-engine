"""ORE-compatible shift-scaled P&L arithmetic over immutable scenario inputs.

The caller supplies factor identities and a pure pricing callback. This module
does not parse market data or define a competing risk-factor key type.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Generic, TypeVar

Key = TypeVar("Key", bound=Hashable)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class ShiftSpec(Generic[Key]):
    key: Key
    size: float
    kind: str = "absolute"
    scheme: str = "central"
    target_size: float | None = None
    down_size: float | None = None

    def __post_init__(self) -> None:
        try:
            hash(self.key)
        except TypeError as exc:
            raise ValueError("factor key must be hashable") from exc
        if self.kind not in {"absolute", "relative"}:
            raise ValueError("shift kind must be absolute or relative")
        if self.scheme not in {"forward", "backward", "central"}:
            raise ValueError("shift scheme must be forward, backward, or central")
        size = _finite(self.size, "shift size")
        if size <= 0:
            raise ValueError("shift size must be positive")
        object.__setattr__(self, "size", size)
        if self.down_size is not None:
            down = _finite(self.down_size, "down shift size")
            if down != size:
                raise ValueError("asymmetric up/down shifts are unsupported")
            object.__setattr__(self, "down_size", down)
        if self.target_size is not None:
            target = _finite(self.target_size, "target shift size")
            if target <= 0:
                raise ValueError("target shift size must be positive")
            object.__setattr__(self, "target_size", target)


@dataclass(frozen=True, slots=True)
class ScenarioValue(Generic[Key]):
    kind: str
    factors: tuple[Key, ...]
    values: Mapping[Key, float]
    npv: float


@dataclass(frozen=True, slots=True)
class FactorSensitivity(Generic[Key]):
    key: Key
    scheme: str
    kind: str
    actual_shift: float
    target_shift: float
    scale: float
    delta_pnl: float
    gamma_pnl: float
    delta_derivative: float
    gamma_derivative: float


@dataclass(frozen=True, slots=True)
class CrossSensitivity(Generic[Key]):
    factors: tuple[Key, Key]
    actual_shifts: tuple[float, float]
    target_shifts: tuple[float, float]
    cross_gamma_pnl: float
    cross_derivative: float


@dataclass(frozen=True, slots=True)
class SensitivityResult(Generic[Key]):
    base_npv: float
    factors: tuple[FactorSensitivity[Key], ...]
    crosses: tuple[CrossSensitivity[Key], ...]
    scenarios: tuple[ScenarioValue[Key], ...]


def bump_and_reprice(
    base_values: Mapping[Key, float],
    shifts: Sequence[ShiftSpec[Key]],
    price: Callable[[Mapping[Key, float]], float],
    *,
    cross_pairs: Sequence[tuple[Key, Key]] = (),
) -> SensitivityResult[Key]:
    """Evaluate base, symmetric up/down, and explicit joint-up scenarios.

    Delta and gamma P&L use ORE's target/actual shift scaling. Derivative
    estimates are separate fields. Cross gamma uses joint-up inclusion-exclusion.
    Factor order is the supplied shift order; cross order is normalized to it.
    """
    if not callable(price):
        raise ValueError("price must be callable")
    if not isinstance(base_values, Mapping) or not base_values:
        raise ValueError("base_values must be a non-empty mapping")
    base = {key: _finite(value, "base factor value") for key, value in base_values.items()}
    specifications = tuple(shifts)
    if not specifications or any(not isinstance(spec, ShiftSpec) for spec in specifications):
        raise ValueError("shifts must contain ShiftSpec values")
    keys = tuple(spec.key for spec in specifications)
    if len(set(keys)) != len(keys) or any(key not in base for key in keys):
        raise ValueError("shift factors must be unique and present in base_values")

    actual: dict[Key, float] = {}
    target: dict[Key, float] = {}
    for spec in specifications:
        raw = spec.size if spec.kind == "absolute" else base[spec.key] * spec.size
        h = _finite(raw, "actual shift size")
        if h <= 0:
            raise ValueError("relative shifts require a positive non-zero base and actual shift")
        actual[spec.key] = h
        target[spec.key] = spec.target_size if spec.target_size is not None else h
        _finite(target[spec.key] / h, "shift scale")

    order = {key: index for index, key in enumerate(keys)}
    pairs: list[tuple[Key, Key]] = []
    seen: set[tuple[Key, Key]] = set()
    for pair in cross_pairs:
        if len(pair) != 2 or pair[0] == pair[1] or any(key not in order for key in pair):
            raise ValueError("cross pairs must contain two distinct shifted factors")
        normalized = tuple(sorted(pair, key=order.__getitem__))
        if normalized in seen:
            raise ValueError("duplicate cross pair")
        seen.add(normalized)
        pairs.append(normalized)
    pairs.sort(key=lambda pair: (order[pair[0]], order[pair[1]]))

    scenarios: list[ScenarioValue[Key]] = []

    def evaluate(kind: str, factors: tuple[Key, ...], values: Mapping[Key, float]) -> float:
        frozen = MappingProxyType(dict(values))
        npv = _finite(price(frozen), "scenario NPV")
        scenarios.append(ScenarioValue(kind, factors, frozen, npv))
        return npv

    base_npv = evaluate("base", (), base)
    up: dict[Key, float] = {}
    down: dict[Key, float] = {}
    for spec in specifications:
        key = spec.key
        up_values = dict(base)
        up_values[key] = _finite(up_values[key] + actual[key], "bumped factor value")
        up[key] = evaluate("up", (key,), up_values)
        down_values = dict(base)
        down_values[key] = _finite(down_values[key] - actual[key], "bumped factor value")
        down[key] = evaluate("down", (key,), down_values)

    factor_results: list[FactorSensitivity[Key]] = []
    for spec in specifications:
        key = spec.key
        h, t = actual[key], target[key]
        if spec.scheme == "forward":
            delta_derivative = (up[key] - base_npv) / h
        elif spec.scheme == "backward":
            delta_derivative = (base_npv - down[key]) / h
        else:
            delta_derivative = (up[key] - down[key]) / (2.0 * h)
        gamma_derivative = (up[key] - 2.0 * base_npv + down[key]) / (h * h)
        factor_results.append(FactorSensitivity(
            key, spec.scheme, spec.kind, h, t, t / h,
            _finite(delta_derivative * t, "delta P&L"),
            _finite(gamma_derivative * t * t, "gamma P&L"),
            _finite(delta_derivative, "delta derivative"),
            _finite(gamma_derivative, "gamma derivative"),
        ))

    cross_results: list[CrossSensitivity[Key]] = []
    for first, second in pairs:
        joint = dict(base)
        joint[first] = _finite(joint[first] + actual[first], "bumped factor value")
        joint[second] = _finite(joint[second] + actual[second], "bumped factor value")
        joint_npv = evaluate("joint_up", (first, second), joint)
        inclusion = joint_npv - up[first] - up[second] + base_npv
        derivative = inclusion / (actual[first] * actual[second])
        cross_results.append(CrossSensitivity(
            (first, second), (actual[first], actual[second]), (target[first], target[second]),
            _finite(derivative * target[first] * target[second], "cross gamma P&L"),
            _finite(derivative, "cross derivative"),
        ))
    return SensitivityResult(base_npv, tuple(factor_results), tuple(cross_results), tuple(scenarios))
