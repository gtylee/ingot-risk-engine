"""Versioned validation records, strict gates, and independent analytic targets."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 1


class Status(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    DIAGNOSTIC_ONLY = "DIAGNOSTIC_ONLY"
    UNSUPPORTED = "UNSUPPORTED"
    EXECUTION_FAILURE = "EXECUTION_FAILURE"
    ENVIRONMENT_BLOCKED = "ENVIRONMENT_BLOCKED"


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    version: int = SCHEMA_VERSION
    input_paths: tuple[str, ...] = ()
    outputs: tuple[Mapping[str, Any], ...] = ()
    capabilities: tuple[str, ...] = ()
    seed: int | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EngineSpec:
    name: str
    engine_version: str
    command: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class CapabilityResult:
    capability: str
    status: Status
    detail: str = ""
    version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class Provenance:
    case_id: str
    engine: str
    engine_version: str
    source_commit: str
    dirty_source_sha256: str
    command: tuple[str, ...]
    input_sha256: Mapping[str, str]
    output_sha256: Mapping[str, str]
    dependency_versions: Mapping[str, str]
    seed: int | None = None
    version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    status: Status
    reference: float | None
    candidate: float | None
    absolute_error: float | None
    tolerance: float | None
    unit: str
    identity: Mapping[str, Any]
    detail: str = ""
    version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class TimingResult:
    phase: str
    status: Status
    samples_seconds: tuple[float, ...]
    median_seconds: float | None
    range_seconds: tuple[float, float] | None
    peak_memory_bytes: int | None
    workload: Mapping[str, Any]
    environment: Mapping[str, Any]
    version: int = SCHEMA_VERSION


def record_dict(record: Any) -> dict[str, Any]:
    """Serialize a versioned record, converting enums/tuples to JSON values."""
    def encode(value: Any) -> Any:
        if isinstance(value, StrEnum):
            return value.value
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "__dataclass_fields__"):
            return {k: encode(v) for k, v in asdict(value).items()}
        if isinstance(value, Mapping):
            return {str(k): encode(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [encode(v) for v in value]
        return value
    return encode(record)


def compare_numeric(metric: str, reference: float, candidate: float, *,
                    unit: str, identity: Mapping[str, Any], atol: float = 1e-12,
                    rtol: float = 1e-10) -> MetricComparison:
    if atol < 0 or rtol < 0 or not math.isfinite(atol + rtol):
        raise ValueError("tolerances must be finite and non-negative")
    if not (math.isfinite(reference) and math.isfinite(candidate)):
        return MetricComparison(metric, Status.FAIL, reference, candidate, None,
                                None, unit, identity, "non-finite value")
    error = abs(reference - candidate)
    limit = atol + rtol * abs(reference)
    return MetricComparison(metric, Status.PASS if error <= limit else Status.FAIL,
                            reference, candidate, error, limit, unit, identity)


def h_function(t: float) -> float:
    """H(t) = (1-exp(-a*t))/a, evaluated stably as a->0 for a=1 here."""
    if t < 0 or not math.isfinite(t):
        raise ValueError("t must be finite and non-negative")
    return -math.expm1(-t)


def zeta_function(alpha: float, t: float, scaling: float = 1.0) -> float:
    """INGOT LGM variance clock for constant alpha: zeta(t)=alpha^2*t/scaling^2."""
    if t < 0 or alpha < 0 or scaling <= 0 or not all(map(math.isfinite, (alpha, t, scaling))):
        raise ValueError("alpha and t must be non-negative and scaling positive")
    return alpha * alpha * t / (scaling * scaling)


def bond_price(discount: float, h: float, x: float, zeta: float) -> float:
    """One-factor Gaussian bond formula with explicitly supplied state inputs."""
    if discount <= 0 or zeta < 0 or not all(map(math.isfinite, (discount, h, x, zeta))):
        raise ValueError("invalid bond inputs")
    return discount * math.exp(-h * x - 0.5 * h * h * zeta)


def numeraire(discount: float, h: float, x: float, zeta: float) -> float:
    """Reciprocal discounted bond numeraire for the supplied analytic state."""
    return 1.0 / bond_price(discount, h, x, zeta)


def fx_forward(spot: float, domestic_discount: float, foreign_discount: float) -> float:
    """Covered-interest-parity FX forward, quoted domestic per foreign."""
    if spot <= 0 or domestic_discount <= 0 or foreign_discount <= 0:
        raise ValueError("spot and discount factors must be positive")
    return spot * foreign_discount / domestic_discount


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(root: Path, include: tuple[str, ...] = ("src",)) -> dict[str, str]:
    """Hash all effective Python sources, including untracked importable files."""
    paths: set[Path] = set()
    for entry in include:
        target = root / entry
        if target.is_file() and target.suffix == ".py":
            paths.add(target)
        elif target.is_dir():
            paths.update(p for p in target.rglob("*.py") if p.is_file())
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(paths)}


def source_hash(root: Path, include: tuple[str, ...] = ("src",)) -> str:
    digest = hashlib.sha256()
    for relative, sha in source_manifest(root, include).items():
        digest.update(relative.encode())
        digest.update(bytes.fromhex(sha))
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record_dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
