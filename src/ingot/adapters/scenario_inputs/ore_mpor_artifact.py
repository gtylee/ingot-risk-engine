"""Identity and axis manifest for source-bound ORE MPOR predecessor cubes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
import json

import numpy as np

from ingot.exposure.kernels import DiscountedMarkCube, NumerairePaths, TradeMarkCube
from ingot.scenario_identity import ScenarioIdentity


SCHEMA_VERSION = "ore-mpor-predecessor-cubes-v2"


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def numerical_content_sha256(
    grid_raw: TradeMarkCube, grid_deflated: DiscountedMarkCube,
    daily_raw: TradeMarkCube, daily_deflated: DiscountedMarkCube,
    daily_numeraires: NumerairePaths,
) -> str:
    """Hash canonical float64 bytes for every published numerical path array."""
    digest = sha256()
    for name, values in (
        ("grid_raw", grid_raw.marks),
        ("grid_deflated", grid_deflated.values),
        ("daily_raw", daily_raw.marks),
        ("daily_deflated", daily_deflated.values),
        ("daily_numeraires", daily_numeraires.values),
    ):
        digest.update(name.encode("ascii") + b"\0")
        array = np.asarray(values, dtype=">f8", order="C")
        digest.update(np.asarray(array.shape, dtype=">u8").tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def expected_cube_source_hashes(run) -> tuple[tuple[str, str], ...]:
    """Return the exact raw-source closure expected on the generated cube."""
    hashes = dict(run.source_sha256)
    for source_name in ("portfolioFile", "fixingDataFile"):
        if source_name not in hashes:
            raise ValueError(f"MPOR predecessor source closure lacks {source_name}")
        hashes[f"swap:{source_name}"] = hashes[source_name]
    return tuple(sorted(hashes.items()))


def expected_daily_dates(grid_dates: tuple[date, ...]) -> tuple[date, ...]:
    if len(grid_dates) < 2:
        raise ValueError("MPOR predecessor grid must contain an interval")
    first, last = grid_dates[0], grid_dates[-1]
    return tuple(first + timedelta(days=offset)
                 for offset in range((last - first).days + 1))


def expected_trade_assignments(run) -> tuple[tuple[str, str], ...]:
    """Read the source portfolio's ordered trade/netting identity."""
    from pathlib import Path
    from xml.etree import ElementTree as ET

    portfolio = run.source_files.get("portfolioFile")
    if portfolio is None or Path(portfolio).is_symlink() or not Path(portfolio).is_file():
        raise ValueError("MPOR predecessor source portfolio is unavailable")
    root = ET.fromstring(Path(portfolio).read_bytes())
    if root.tag != "Portfolio":
        raise ValueError("MPOR predecessor source portfolio root is invalid")
    assignments = []
    for trade in root.findall("./Trade"):
        trade_id = (trade.get("id") or "").strip()
        netting_nodes = trade.findall("./Envelope/NettingSetId")
        if (not trade_id or len(netting_nodes) != 1
                or not (netting_nodes[0].text or "").strip()):
            raise ValueError("MPOR source trade/netting identity is incomplete")
        assignments.append((trade_id, (netting_nodes[0].text or "").strip()))
    result = tuple(assignments)
    if (not result or len({trade for trade, _ in result}) != len(result)):
        raise ValueError("MPOR source trade/netting identity is empty or duplicated")
    return result


@dataclass(frozen=True, slots=True)
class OreMporArtifactLineage:
    """Schema-versioned source, model, factor, path, and cube-axis identity."""

    schema_version: str
    scenario_identity: ScenarioIdentity
    grid_dates: tuple[date, ...]
    daily_dates: tuple[date, ...]
    trade_ids: tuple[str, ...]
    assignments: tuple[tuple[str, str], ...]
    factor_order: tuple[str, ...]
    stream_algorithm: str
    stream_seed: int
    model_spec_fingerprint: str
    grid_fingerprint: str
    model_fingerprints: tuple[tuple[str, str], ...]
    curve_fingerprints: tuple[tuple[str, str], ...]
    source_sha256: tuple[tuple[str, str], ...]
    configuration_sha256: str
    numerical_content_sha256: str
    artifact_sha256: str

    def __post_init__(self) -> None:
        grid_dates = tuple(self.grid_dates)
        daily_dates = tuple(self.daily_dates)
        trade_ids = tuple(self.trade_ids)
        assignments = tuple((str(trade), str(netting)) for trade, netting in self.assignments)
        factors = tuple(self.factor_order)
        model_hashes = tuple(self.model_fingerprints)
        curve_hashes = tuple(self.curve_fingerprints)
        source_hashes = tuple(self.source_sha256)
        if (self.schema_version != SCHEMA_VERSION
                or not isinstance(self.scenario_identity, ScenarioIdentity)
                or len(grid_dates) < 2
                or grid_dates[0] != self.scenario_identity.clock_reference_date
                or any(a >= b for a, b in zip(grid_dates, grid_dates[1:]))
                or not daily_dates
                or daily_dates != expected_daily_dates(grid_dates)
                or not trade_ids or len(set(trade_ids)) != len(trade_ids)
                or any(not value for value in trade_ids)
                or len(assignments) != len(trade_ids)
                or tuple(trade for trade, _ in assignments) != trade_ids
                or any(not netting for _, netting in assignments)
                or not factors or len(set(factors)) != len(factors)
                or not self.stream_algorithm
                or type(self.stream_seed) is not int or self.stream_seed < 0
                or not self._is_sha256(self.model_spec_fingerprint)
                or not self._is_sha256(self.grid_fingerprint)
                or not model_hashes or not curve_hashes
                or not source_hashes
                or any(not key or not self._is_sha256(value)
                       for pairs in (model_hashes, curve_hashes, source_hashes)
                       for key, value in pairs)
                or any(len({key for key, _ in pairs}) != len(pairs)
                       for pairs in (model_hashes, curve_hashes, source_hashes))
                or not self._is_sha256(self.configuration_sha256)
                or not self._is_sha256(self.numerical_content_sha256)
                or not self._is_sha256(self.artifact_sha256)):
            raise ValueError("MPOR predecessor artifact lineage is incomplete or malformed")
        object.__setattr__(self, "grid_dates", grid_dates)
        object.__setattr__(self, "daily_dates", daily_dates)
        object.__setattr__(self, "trade_ids", trade_ids)
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(self, "factor_order", factors)
        object.__setattr__(self, "model_fingerprints", model_hashes)
        object.__setattr__(self, "curve_fingerprints", curve_hashes)
        object.__setattr__(self, "source_sha256", source_hashes)
        if self.artifact_sha256 != _artifact_digest(self):
            raise ValueError("MPOR predecessor artifact digest does not match its lineage fields")

    @staticmethod
    def _is_sha256(value: str) -> bool:
        return (isinstance(value, str) and len(value) == 64
                and all(char in "0123456789abcdef" for char in value))

    def assert_compatible(self, run, cubes) -> None:
        """Reject a cube unless its full source/model/axis closure matches ``run``."""
        grid_dates = tuple(run.generated.scenarios.grid.calendar_dates)
        source_assignments = expected_trade_assignments(run)
        if (tuple(cubes.assignments) != source_assignments
                or tuple(cubes.grid_raw.trade_ids) != tuple(trade for trade, _ in source_assignments)):
            raise ValueError("MPOR cube trades or netting assignments differ from source portfolio")
        expected_sources = expected_cube_source_hashes(run)
        expected = build_ore_mpor_artifact_lineage(
            run, expected_sources, grid_dates=grid_dates,
            daily_dates=expected_daily_dates(grid_dates),
            trade_ids=tuple(cubes.grid_raw.trade_ids),
            assignments=tuple(cubes.assignments),
            numerical_content_sha256=numerical_content_sha256(
                cubes.grid_raw, cubes.grid_deflated, cubes.daily_raw,
                cubes.daily_deflated, cubes.daily_numeraires),
        )
        if self != expected:
            raise ValueError("MPOR cube lineage does not match the consumer's source/configuration")
        if (tuple(cubes.source_sha256) != expected.source_sha256
                or cubes.grid_raw.identity != expected.scenario_identity
                or cubes.grid_deflated.identity != expected.scenario_identity
                or cubes.daily_raw.identity != expected.scenario_identity
                or cubes.daily_deflated.identity != expected.scenario_identity
                or cubes.daily_numeraires.identity != expected.scenario_identity
                or tuple(cubes.grid_raw.dates) != expected.grid_dates
                or tuple(cubes.grid_deflated.dates) != expected.grid_dates
                or tuple(cubes.daily_raw.dates) != expected.daily_dates
                or tuple(cubes.daily_deflated.dates) != expected.daily_dates
                or tuple(cubes.daily_numeraires.dates) != expected.daily_dates
                or tuple(cubes.grid_raw.trade_ids) != expected.trade_ids
                or tuple(cubes.grid_deflated.trade_ids) != expected.trade_ids
                or tuple(cubes.daily_raw.trade_ids) != expected.trade_ids
                or tuple(cubes.daily_deflated.trade_ids) != expected.trade_ids
                or tuple(cubes.assignments) != expected.assignments):
            raise ValueError("MPOR cube axes or raw-source hashes differ from their lineage")


def build_ore_mpor_artifact_lineage(
    run, source_sha256: tuple[tuple[str, str], ...], *,
    grid_dates: tuple[date, ...], daily_dates: tuple[date, ...],
    trade_ids: tuple[str, ...], assignments: tuple[tuple[str, str], ...],
    numerical_content_sha256: str,
) -> OreMporArtifactLineage:
    generated = run.generated
    scenarios = generated.scenarios
    sources = tuple(sorted(source_sha256))
    expected_sources = expected_cube_source_hashes(run)
    if sources != expected_sources:
        raise ValueError("MPOR cube source hashes differ from the calibrated predecessor inputs")
    if (tuple(assignments) != expected_trade_assignments(run)
            or tuple(trade_ids) != tuple(trade for trade, _ in assignments)):
        raise ValueError("MPOR cube trades or netting assignments differ from source portfolio")
    configuration_sha256 = _digest({
        "source_sha256": list(run.source_sha256),
        "generated_source_sha256": list(generated.source_sha256),
        "model_spec_fingerprint": scenarios.model_spec_fingerprint,
        "grid_fingerprint": scenarios.grid_fingerprint,
        "factor_order": list(generated.factor_order),
        "market_roles": list(generated.market_role_configurations),
        "market_references": list(generated.market_references),
    })
    values = {
        "schema_version": SCHEMA_VERSION,
        "scenario_identity": scenarios.identity,
        "grid_dates": tuple(grid_dates),
        "daily_dates": tuple(daily_dates),
        "trade_ids": tuple(trade_ids),
        "assignments": tuple(assignments),
        "factor_order": tuple(generated.factor_order),
        "stream_algorithm": generated.stream_algorithm,
        "stream_seed": generated.stream_seed,
        "model_spec_fingerprint": scenarios.model_spec_fingerprint,
        "grid_fingerprint": scenarios.grid_fingerprint,
        "model_fingerprints": tuple(sorted(scenarios.model_fingerprints.items())),
        "curve_fingerprints": tuple(sorted(scenarios.curve_fingerprints.items())),
        "source_sha256": sources,
        "configuration_sha256": configuration_sha256,
        "numerical_content_sha256": numerical_content_sha256,
        "artifact_sha256": "",
    }
    values["artifact_sha256"] = _artifact_digest_values(values)
    return OreMporArtifactLineage(**values)


@dataclass(frozen=True, slots=True)
class OreMporPredecessorCubes:
    """Grid and daily raw/deflated swap cubes with verified producer lineage."""

    grid_raw: TradeMarkCube
    grid_deflated: DiscountedMarkCube
    daily_raw: TradeMarkCube
    daily_deflated: DiscountedMarkCube
    daily_numeraires: NumerairePaths
    assignments: tuple[tuple[str, str], ...]
    source_sha256: tuple[tuple[str, str], ...]
    lineage: OreMporArtifactLineage
    scope: str = "ORE_LGM_predecessor_swap_marks_source_grid_and_flat_forward_daily_projection"

    def __post_init__(self) -> None:
        if (self.grid_raw.identity != self.grid_deflated.identity
                or self.daily_raw.identity != self.daily_deflated.identity
                or self.grid_raw.identity != self.daily_raw.identity
                or self.daily_raw.identity != self.daily_numeraires.identity
                or self.grid_raw.dates != self.grid_deflated.dates
                or self.daily_raw.path_ids != self.daily_numeraires.path_ids
                or self.grid_raw.trade_ids != self.grid_deflated.trade_ids
                or self.daily_raw.trade_ids != self.daily_deflated.trade_ids
                or self.grid_raw.trade_ids != self.daily_raw.trade_ids
                or self.daily_raw.dates != self.daily_numeraires.dates
                or self.daily_raw.dates != self.daily_deflated.dates
                or self.daily_raw.currency != self.daily_deflated.currency
                or self.daily_raw.currency != self.daily_numeraires.identity.base_currency):
            raise ValueError("MPOR predecessor raw/deflated axes or identities differ")
        assignments = tuple((str(trade), str(netting)) for trade, netting in self.assignments)
        sources = tuple(sorted(self.source_sha256))
        if (tuple(trade for trade, _ in assignments) != self.grid_raw.trade_ids
                or len({trade for trade, _ in assignments}) != len(assignments)
                or any(not netting for _, netting in assignments)):
            raise ValueError("source netting assignments must cover each predecessor swap")
        if (len({name for name, _ in sources}) != len(sources)
                or not isinstance(self.lineage, OreMporArtifactLineage)
                or self.lineage.scenario_identity != self.grid_raw.identity
                or self.lineage.grid_dates != self.grid_raw.dates
                or self.lineage.grid_dates != self.grid_deflated.dates
                or self.lineage.daily_dates != self.daily_raw.dates
                or self.lineage.daily_dates != self.daily_deflated.dates
                or self.lineage.daily_dates != self.daily_numeraires.dates
                or self.lineage.trade_ids != self.grid_raw.trade_ids
                or self.lineage.assignments != assignments
                or self.lineage.source_sha256 != sources
                or self.lineage.numerical_content_sha256 != numerical_content_sha256(
                    self.grid_raw, self.grid_deflated, self.daily_raw,
                    self.daily_deflated, self.daily_numeraires)):
            raise ValueError("predecessor cube source lineage or provenance is inconsistent")
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(self, "source_sha256", sources)


def _artifact_digest(lineage: OreMporArtifactLineage) -> str:
    return _artifact_digest_values({
        "schema_version": lineage.schema_version,
        "scenario_identity": lineage.scenario_identity,
        "grid_dates": lineage.grid_dates,
        "daily_dates": lineage.daily_dates,
        "trade_ids": lineage.trade_ids,
        "assignments": lineage.assignments,
        "factor_order": lineage.factor_order,
        "stream_algorithm": lineage.stream_algorithm,
        "stream_seed": lineage.stream_seed,
        "model_spec_fingerprint": lineage.model_spec_fingerprint,
        "grid_fingerprint": lineage.grid_fingerprint,
        "model_fingerprints": lineage.model_fingerprints,
        "curve_fingerprints": lineage.curve_fingerprints,
        "source_sha256": lineage.source_sha256,
        "configuration_sha256": lineage.configuration_sha256,
        "numerical_content_sha256": lineage.numerical_content_sha256,
    })


def _artifact_digest_values(values: dict[str, object]) -> str:
    identity = values["scenario_identity"]
    payload = {
        "schema_version": values["schema_version"],
        "scenario_identity": {
            "run_id": identity.run_id,
            "base_currency": identity.base_currency,
            "measure_currency": identity.measure_currency,
            "measure": identity.measure,
            "clock_reference_date": identity.clock_reference_date.isoformat(),
            "day_counter": identity.day_counter,
            "path_ids": [[type(value).__name__, value] for value in identity.path_ids],
        },
        "grid_dates": [value.isoformat() for value in values["grid_dates"]],
        "daily_dates": [value.isoformat() for value in values["daily_dates"]],
        "trade_ids": list(values["trade_ids"]),
        "assignments": [list(value) for value in values["assignments"]],
        "factor_order": list(values["factor_order"]),
        "stream_algorithm": values["stream_algorithm"],
        "stream_seed": values["stream_seed"],
        "model_spec_fingerprint": values["model_spec_fingerprint"],
        "grid_fingerprint": values["grid_fingerprint"],
        "model_fingerprints": [list(value) for value in values["model_fingerprints"]],
        "curve_fingerprints": [list(value) for value in values["curve_fingerprints"]],
        "source_sha256": [list(value) for value in values["source_sha256"]],
        "configuration_sha256": values["configuration_sha256"],
        "numerical_content_sha256": values["numerical_content_sha256"],
    }
    return _digest(payload)


__all__ = [
    "OreMporArtifactLineage", "OreMporPredecessorCubes", "SCHEMA_VERSION",
    "build_ore_mpor_artifact_lineage", "expected_cube_source_hashes",
    "numerical_content_sha256",
    "expected_trade_assignments",
]
