"""Immutable equal-mass exposure populations partitioned by cheap proxy scores.

The partition must be fixed before expensive exact marks are sampled. No
assumption of proxy correctness is required for the stratified CDF estimator.
Neither the partition nor the delta helper is a model or a scenario generator.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from numbers import Real
from typing import Literal

import numpy as np

from ingot.exposure.array_storage import Float64Array
from ingot.scenario_identity import ScenarioIdentity


PathId = int | str
ValueBasis = Literal["raw", "numeraire_deflated"]
_DEFAULT_CUTS = (.90, .95, .98, .99)


def _has_forbidden_numeric(values) -> bool:
    if isinstance(values, (bool, np.bool_)) or np.ma.isMaskedArray(values):
        return True
    if isinstance(values, np.ndarray):
        return values.dtype.kind not in "iuf"
    return (isinstance(values, Sequence) and not isinstance(values, (str, bytes))
            and any(_has_forbidden_numeric(v) for v in values))


def _finite_array(values, *, label: str) -> np.ndarray:
    """Snapshot a real float64 numeric input without dropping masks."""
    if type(values) is Float64Array:
        return values.array
    if _has_forbidden_numeric(values):
        raise ValueError(f"{label} must be unmasked real numeric values")
    try:
        raw = np.asarray(values)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{label} must be real numeric values")
        with np.errstate(over="ignore", invalid="ignore"):
            data = np.array(raw, dtype=np.float64, copy=True, order="C")
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{label} must be finite real numeric values") from exc
    if not np.isfinite(data).all():
        raise ValueError(f"{label} must be finite real numeric values")
    return data


def _probability(value: float, *, label: str) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not isfinite(value) or not 0 < value < 1):
        raise ValueError(f"{label} must lie strictly between zero and one")
    level = float(value)
    if not 0 < level < 1:
        raise ValueError(f"{label} is not representable in float64")
    return level


def _name(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


def _digest_metadata(data) -> str:
    return sha256(json.dumps(data, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ExposurePoint:
    """One legal netting set and exposure event in an identified path run.

    For closeout, observation_date is the default/event date and closeout_date
    the actual closeout date. The callback must implement the declared economic
    definition (including any collateral, settlements and history) at this
    point. Currency and measure come from the source ScenarioIdentity.
    """
    identity: ScenarioIdentity = field(repr=False)
    netting_set: str
    observation_date: date
    exposure_definition: str
    closeout_date: date | None = None
    value_basis: ValueBasis = "raw"

    def __post_init__(self) -> None:
        if type(self.identity) is not ScenarioIdentity:
            raise ValueError("exposure point requires a ScenarioIdentity")
        _name(self.netting_set, "netting set")
        _name(self.exposure_definition, "exposure definition")
        if (type(self.observation_date) is not date
                or self.observation_date < self.identity.clock_reference_date):
            raise ValueError("exposure observation date must follow the scenario reference date")
        if self.closeout_date is not None and (
                type(self.closeout_date) is not date or self.closeout_date < self.observation_date):
            raise ValueError("closeout date must be on or after the observation date")
        if self.value_basis not in ("raw", "numeraire_deflated"):
            raise ValueError("value basis must be raw or numeraire_deflated")

    @property
    def currency(self) -> str:
        return self.identity.base_currency

    @property
    def value_date(self) -> date:
        return self.closeout_date if self.closeout_date is not None else self.observation_date

    def _metadata(self) -> tuple:
        source = self.identity
        return (
            source.run_id, source.base_currency, source.measure_currency, source.measure,
            source.clock_reference_date.isoformat(), source.day_counter, source.path_ids,
            self.netting_set, self.observation_date.isoformat(),
            self.closeout_date.isoformat() if self.closeout_date is not None else None,
            self.value_basis, self.exposure_definition,
        )


@dataclass(frozen=True, slots=True)
class ProxyStratum:
    """Non-empty source-order index set within the nominal population."""
    label: str
    positions: tuple[int, ...]

    def __post_init__(self) -> None:
        _name(self.label, "stratum label")
        positions = tuple(self.positions)
        if (not positions or any(type(i) is not int or i < 0 for i in positions)
                or any(a >= b for a, b in zip(positions, positions[1:]))):
            raise ValueError("stratum positions must be nonempty, unique and increasing")
        object.__setattr__(self, "positions", positions)

    @property
    def size(self) -> int:
        return len(self.positions)


@dataclass(frozen=True, slots=True)
class ProxyStratification:
    """A frozen partition; all nominal path IDs have equal probability mass.

    The digest binds the actual membership, source identity, scope, and proxy
    semantics. It authenticates these supplied inputs, not their economic
    correctness. Reuse this object across independent allocation seeds.
    """
    point: ExposurePoint
    proxy_id: str
    proxy_scores: Float64Array | None = field(default=None, repr=False)
    stratum_labels: tuple[str, ...] | None = field(default=None, repr=False)
    cut_fractions: tuple[float, ...] | None = None
    nominal_weighting: Literal["equal"] = "equal"
    strata: tuple[ProxyStratum, ...] = field(init=False, repr=False)
    scheme: Literal["rank_cut", "explicit"] = field(init=False)
    proxy_score_digest: str | None = field(init=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        if type(self.point) is not ExposurePoint:
            raise ValueError("stratification requires an ExposurePoint")
        _name(self.proxy_id, "proxy identity")
        if self.nominal_weighting != "equal":
            raise ValueError("only equal nominal population masses are supported")
        if (self.proxy_scores is None) == (self.stratum_labels is None):
            raise ValueError("provide either proxy scores or explicit stratum labels")
        size = self.population_size
        if any(type(item) not in {int, str} for item in self.point.identity.path_ids):
            raise ValueError("nominal path IDs must be plain integers or strings")
        if self.stratum_labels is not None:
            if (self.cut_fractions is not None
                    or isinstance(self.stratum_labels, (str, bytes))
                    or np.ma.isMaskedArray(self.stratum_labels)):
                raise ValueError("explicit stratum labels cannot have rank cuts or masks")
            labels = tuple(self.stratum_labels)
            if len(labels) != size:
                raise ValueError("stratum labels must align with ordered nominal paths")
            groups: dict[str, list[int]] = {}
            for position, label in enumerate(labels):
                _name(label, "stratum label")
                groups.setdefault(label, []).append(position)
            strata = tuple(ProxyStratum(label, tuple(positions))
                           for label, positions in groups.items())
            object.__setattr__(self, "stratum_labels", labels)
            object.__setattr__(self, "scheme", "explicit")
            object.__setattr__(self, "proxy_score_digest", None)
        else:
            scores = _finite_array(self.proxy_scores, label="proxy scores")
            if scores.shape != (size,):
                raise ValueError("proxy scores must align with ordered nominal paths")
            if np.ma.isMaskedArray(self.cut_fractions):
                raise ValueError("stratum cuts must be unmasked probabilities")
            cuts = tuple(_probability(q, label="stratum cut") for q in (
                _DEFAULT_CUTS if self.cut_fractions is None else self.cut_fractions))
            if any(a >= b for a, b in zip(cuts, cuts[1:])):
                raise ValueError("stratum cuts must be strictly increasing")
            boundaries = _rank_boundaries(size, cuts)
            order = np.argsort(scores, kind="stable")
            strata = tuple(
                ProxyStratum(f"ranks:{a}:{b}", tuple(map(int, np.sort(order[a:b]))))
                for a, b in zip(boundaries, boundaries[1:])
            )
            owner = Float64Array.from_values(scores, (size,), name="proxy scores")
            object.__setattr__(self, "proxy_scores", owner)
            object.__setattr__(self, "cut_fractions", cuts)
            object.__setattr__(self, "scheme", "rank_cut")
            object.__setattr__(self, "proxy_score_digest", sha256(
                owner.array.astype("<f8", copy=False).tobytes()).hexdigest())
        object.__setattr__(self, "strata", strata)
        object.__setattr__(self, "digest", _digest_metadata((
            "proxy-stratification-v1", self.point._metadata(), self.proxy_id,
            self.scheme, self.cut_fractions, self.proxy_score_digest,
            self.nominal_weighting, tuple((s.label, s.positions) for s in strata),
        )))

    @property
    def population_size(self) -> int:
        return len(self.point.identity.path_ids)


def _rank_boundaries(size: int, cuts: tuple[float, ...]) -> tuple[int, ...]:
    # Decimal cuts yield exact rank boundaries (e.g. 0.98 * 100 = 98).
    boundaries = (0, *(int(Fraction(str(q)) * size) for q in cuts), size)
    return tuple(dict.fromkeys(boundaries))


def prepare_proxy_stratification(
    *,
    point: ExposurePoint,
    proxy_id: str,
    proxy_scores=None,
    stratum_cuts: Sequence[float] | None = None,
    stratum_labels: Sequence[str] | None = None,
    nominal_weighting: Literal["equal"] = "equal",
) -> ProxyStratification:
    """Bind one score/label per source path in its exact declared ID order.

    Choose either real-valued proxy scores (rank buckets) or caller-supplied
    stratum labels. Score ties are broken by the original path order, then
    sorted back to source order *within* each bucket. Duplicate integer rank
    boundaries from small populations are collapsed; no empty bucket is
    sampled or endowed with mass. Explicit labels are ordered by first
    occurrence. Both schemes depend only on information supplied before exact
    sampling, never on evaluated marks returned by the callback.
    """
    return ProxyStratification(
        point=point, proxy_id=proxy_id, proxy_scores=proxy_scores,
        stratum_labels=stratum_labels, cut_fractions=stratum_cuts,
        nominal_weighting=nominal_weighting,
    )


def delta_proxy_scores(
    *, factor_moves, deltas, reference_mark=0.0, positive_part: bool = False,
) -> np.ndarray:
    """Cheap signed linear score using caller-supplied physical factor changes.

    factor_moves: [path, factor]; deltas: frozen [factor] or path-specific
    [path, factor]; reference_mark: scalar or [path]. A dynamic closeout
    proxy may use deltas at the default state and moves from default to
    closeout, with a caller-selected frozen collateral/gap convention.
    This does not calculate those states, Greeks, collateral, or exact marks.
    """
    moves = _finite_array(factor_moves, label="factor moves")
    delta = _finite_array(deltas, label="deltas")
    base = _finite_array(reference_mark, label="reference mark")
    if moves.ndim != 2 or not all(moves.shape):
        raise ValueError("factor moves must have nonempty [path, factor] dimensions")
    count, factors = moves.shape
    if delta.shape not in {(factors,), (count, factors)}:
        raise ValueError("deltas must be [factor] or aligned [path, factor]")
    if base.shape not in {(), (count,)}:
        raise ValueError("reference mark must be scalar or one value per path")
    if type(positive_part) is not bool:
        raise ValueError("positive_part must be Boolean")
    with np.errstate(over="ignore", invalid="ignore"):
        values = base + np.sum(moves * delta, axis=1)
    if not np.isfinite(values).all():
        raise ValueError("delta proxy arithmetic produced nonfinite values")
    return np.maximum(values, 0.0) if positive_part else values


__all__ = [
    "ExposurePoint", "ProxyStratification", "ProxyStratum",
    "delta_proxy_scores", "prepare_proxy_stratification",
]
