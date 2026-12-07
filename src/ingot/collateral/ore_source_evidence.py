"""Typed lineage contracts for generated ORE collateral source artifacts."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re
from typing import Literal

from ingot.scenario_identity import ScenarioIdentity

from .ore_request_errors import UnsupportedOreCollateralRequest

SOURCE_MARKET_REFERENCE_KEYS = (
    "Setup.marketDataFile",
    "Setup.fixingDataFile",
    "Setup.curveConfigFile",
    "Setup.conventionsFile",
    "Setup.marketConfigFile",
    "Setup.pricingEnginesFile",
    "Analytics.simulation.pricingEnginesFile",
)


@dataclass(frozen=True)
class SourcePrerequisite:
    """Named readiness item which XML parsing alone cannot verify."""

    name: str
    availability: str
    source_reference: str
    reason: str


@dataclass(frozen=True)
class SourceCubeLineage:
    """XML-bound relation between the producer run and its XVA consumer."""

    producer_output_path: str
    consumer_output_path: str
    producer_cube_file: str
    producer_scenario_file: str
    consumer_cube_reference: str
    consumer_scenario_reference: str
    expected_cube_artifact: str
    expected_scenario_artifact: str
    producer_portfolio_file: str
    producer_simulation_file: str
    producer_simulation_active: bool
    producer_store_flows: bool
    producer_asof_date: date
    producer_base_currency: str
    simulation_grid_count: int
    simulation_grid_period: str
    simulation_discretization: str
    simulation_scenario: str
    simulation_calendar: tuple[str, ...]
    simulation_sequence: str
    simulation_seed: int
    simulation_samples: int
    source_sha256: tuple[tuple[str, str], ...]
    market_source_files: tuple[tuple[str, str, str], ...]
    unresolved_market_files: tuple[tuple[str, str], ...]

    @property
    def producer_request_sha256(self) -> str:
        """Fingerprint the declared producer request and its captured inputs."""
        return _request_fingerprint(
            "producer",
            self,
            ("producer_ore_xml", "producer_simulation_xml", "producer_portfolio_xml"),
            {
                "output_path": self.producer_output_path,
                "cube_artifact": self.expected_cube_artifact,
                "scenario_artifact": self.expected_scenario_artifact,
                "asof_date": self.producer_asof_date.isoformat(),
                "base_currency": self.producer_base_currency,
                "grid_count": self.simulation_grid_count,
                "grid_period": self.simulation_grid_period,
                "discretization": self.simulation_discretization,
                "scenario": self.simulation_scenario,
                "calendar": self.simulation_calendar,
                "sequence": self.simulation_sequence,
                "seed": self.simulation_seed,
                "samples": self.simulation_samples,
                "store_flows": self.producer_store_flows,
            },
        )

    @property
    def expected_sibling_request_sha256(self) -> str:
        """Fingerprint the consumer request which names the producer artifacts."""
        return _request_fingerprint(
            "consumer",
            self,
            ("consumer_ore_xml", "consumer_netting_xml"),
            {
                "output_path": self.consumer_output_path,
                "cube_reference": self.consumer_cube_reference,
                "scenario_reference": self.consumer_scenario_reference,
                "producer_cube_artifact": self.expected_cube_artifact,
                "producer_scenario_artifact": self.expected_scenario_artifact,
            },
        )

    @property
    def market_source_lineage_sha256(self) -> str | None:
        """Hash the declared producer market config and resolved raw input files.

        A missing referenced market source means lineage is unavailable. The
        producer XML hash alone is not treated as proof of market contents.
        """
        names = tuple(name for name, _, _ in self.market_source_files)
        if (self.unresolved_market_files or len(names) != len(set(names))
                or set(names) != set(SOURCE_MARKET_REFERENCE_KEYS)):
            return None
        if any(re.fullmatch(r"[0-9a-f]{64}", digest) is None
               for _, _, digest in self.market_source_files):
            return None
        source_hashes = dict(self.source_sha256)
        producer_hash = source_hashes.get("producer_ore_xml")
        if producer_hash is None or re.fullmatch(r"[0-9a-f]{64}", producer_hash) is None:
            raise UnsupportedOreCollateralRequest("source lineage lacks producer ORE XML hash")
        return _stable_sha256({
            "producer_ore_xml_sha256": producer_hash,
            "base_currency": self.producer_base_currency,
            "resolved_market_files": self.market_source_files,
        })


@dataclass(frozen=True, slots=True)
class SourceRunBinding:
    """Digest identity shared by sibling artifacts from one generated run."""

    run_id: str
    scenario_identity_sha256: str
    ordered_dates_sha256: str
    ordered_path_ids_sha256: str
    producer_request_sha256: str
    expected_sibling_request_sha256: str
    market_source_lineage_sha256: str
    trade_cube_sha256: str
    scenario_data_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("source run binding needs a non-empty run_id")
        for name in (
            "scenario_identity_sha256", "ordered_dates_sha256", "ordered_path_ids_sha256",
            "producer_request_sha256", "expected_sibling_request_sha256",
            "market_source_lineage_sha256", "trade_cube_sha256", "scenario_data_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")

    @classmethod
    def for_run(
        cls,
        *,
        identity: ScenarioIdentity,
        ordered_dates: tuple[date, ...],
        ordered_path_ids: tuple[int | str, ...],
        producer_request_sha256: str,
        expected_sibling_request_sha256: str,
        market_source_lineage_sha256: str,
        trade_cube_sha256: str,
        scenario_data_sha256: str,
    ) -> SourceRunBinding:
        return cls(
            run_id=identity.run_id,
            scenario_identity_sha256=_identity_sha256(identity),
            ordered_dates_sha256=_stable_sha256(tuple(day.isoformat() for day in ordered_dates)),
            ordered_path_ids_sha256=_stable_sha256(ordered_path_ids),
            producer_request_sha256=producer_request_sha256,
            expected_sibling_request_sha256=expected_sibling_request_sha256,
            market_source_lineage_sha256=market_source_lineage_sha256,
            trade_cube_sha256=trade_cube_sha256,
            scenario_data_sha256=scenario_data_sha256,
        )


@dataclass(frozen=True, slots=True)
class GeneratedOutputArtifact:
    """Exact non-empty bytes read from a generated INGOT output artifact."""

    role: Literal["trade_cube", "scenario_data"]
    relative_path: str
    content: bytes
    run_binding: SourceRunBinding
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if self.role not in {"trade_cube", "scenario_data"}:
            raise ValueError("generated artifact role must be trade_cube or scenario_data")
        if not isinstance(self.relative_path, str) or not self.relative_path:
            raise ValueError("generated artifact relative_path is required")
        path = PurePosixPath(self.relative_path)
        if path.is_absolute() or ".." in path.parts or "\\" in self.relative_path:
            raise ValueError("generated artifact path must be a normalized relative POSIX path")
        if not isinstance(self.content, bytes) or not self.content:
            raise ValueError("generated artifact content must be non-empty bytes")
        if not isinstance(self.run_binding, SourceRunBinding):
            raise ValueError("generated artifact needs a typed SourceRunBinding")
        object.__setattr__(self, "relative_path", path.as_posix())
        object.__setattr__(self, "sha256", sha256(self.content).hexdigest())


@dataclass(frozen=True, slots=True)
class VerifiedSourceRunEvidence:
    """Typed evidence binding generated artifacts to one source and sibling run."""

    identity: ScenarioIdentity
    ordered_dates: tuple[date, ...]
    ordered_path_ids: tuple[int | str, ...]
    run_binding: SourceRunBinding
    trade_cube: GeneratedOutputArtifact | None
    scenario_data: GeneratedOutputArtifact | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ordered_dates", tuple(self.ordered_dates))
        object.__setattr__(self, "ordered_path_ids", tuple(self.ordered_path_ids))

    def validate_against(self, lineage: SourceCubeLineage) -> None:
        """Reject artifact evidence that does not match the parsed XML request."""
        if not isinstance(lineage, SourceCubeLineage):
            raise TypeError("source evidence requires SourceCubeLineage")
        if not isinstance(self.identity, ScenarioIdentity):
            raise UnsupportedOreCollateralRequest("source run evidence needs a ScenarioIdentity")
        market_lineage = lineage.market_source_lineage_sha256
        if market_lineage is None:
            missing = [name for name, _ in lineage.unresolved_market_files]
            raise UnsupportedOreCollateralRequest(
                f"source run market file lineage is unresolved: {missing}")
        if not self.identity.run_id.strip():
            raise UnsupportedOreCollateralRequest("source run identity is empty")
        if self.identity.clock_reference_date != lineage.producer_asof_date:
            raise UnsupportedOreCollateralRequest("source run identity clock date does not match")
        if (self.identity.base_currency != lineage.producer_base_currency
                or self.identity.measure_currency != lineage.producer_base_currency):
            raise UnsupportedOreCollateralRequest("source run identity currency does not match producer base")
        if not self.ordered_dates or any(type(day) is not date for day in self.ordered_dates):
            raise UnsupportedOreCollateralRequest("source run ordered dates must be non-empty dates")
        if self.ordered_dates[0] != lineage.producer_asof_date:
            raise UnsupportedOreCollateralRequest("source run ordered dates must start at producer as-of date")
        if any(right <= left for left, right in zip(self.ordered_dates, self.ordered_dates[1:])):
            raise UnsupportedOreCollateralRequest("source run dates must be strictly increasing")
        if not self.ordered_path_ids or len(set(self.ordered_path_ids)) != len(self.ordered_path_ids):
            raise UnsupportedOreCollateralRequest("source run ordered path IDs must be non-empty and unique")
        if self.ordered_path_ids != self.identity.path_ids:
            raise UnsupportedOreCollateralRequest("source run path IDs do not match ScenarioIdentity order")
        if len(self.ordered_path_ids) != lineage.simulation_samples:
            raise UnsupportedOreCollateralRequest("source run path count does not match producer simulation samples")
        expected_binding = SourceRunBinding.for_run(
            identity=self.identity,
            ordered_dates=self.ordered_dates,
            ordered_path_ids=self.ordered_path_ids,
            producer_request_sha256=lineage.producer_request_sha256,
            expected_sibling_request_sha256=lineage.expected_sibling_request_sha256,
            market_source_lineage_sha256=market_lineage,
            trade_cube_sha256=self.run_binding.trade_cube_sha256,
            scenario_data_sha256=self.run_binding.scenario_data_sha256,
        )
        if self.run_binding != expected_binding:
            raise UnsupportedOreCollateralRequest("source run identity or ordered lineage binding does not match")
        self._validate_artifact(
            self.trade_cube, "trade_cube", lineage.expected_cube_artifact, expected_binding,
        )
        self._validate_artifact(
            self.scenario_data, "scenario_data", lineage.expected_scenario_artifact, expected_binding,
        )

    @staticmethod
    def _validate_artifact(
        artifact: GeneratedOutputArtifact | None,
        role: Literal["trade_cube", "scenario_data"],
        expected_path: str,
        expected_binding: SourceRunBinding,
    ) -> None:
        if not isinstance(artifact, GeneratedOutputArtifact):
            raise UnsupportedOreCollateralRequest(f"source run is missing generated {role} bytes")
        if artifact.role != role or artifact.relative_path != expected_path:
            raise UnsupportedOreCollateralRequest(f"generated {role} does not match the bound source artifact")
        if artifact.run_binding != expected_binding:
            raise UnsupportedOreCollateralRequest(f"generated {role} run lineage does not match source evidence")
        expected_digest = (expected_binding.trade_cube_sha256 if role == "trade_cube"
                           else expected_binding.scenario_data_sha256)
        if artifact.sha256 != expected_digest:
            raise UnsupportedOreCollateralRequest(f"generated {role} bytes do not match the bound artifact digest")


def _request_fingerprint(
    label: str,
    lineage: SourceCubeLineage,
    source_names: tuple[str, ...],
    request_fields: dict[str, object],
) -> str:
    source_hashes = dict(lineage.source_sha256)
    if len(source_hashes) != len(lineage.source_sha256):
        raise UnsupportedOreCollateralRequest("source lineage has duplicate source hash names")
    absent = [name for name in source_names if name not in source_hashes]
    if absent:
        raise UnsupportedOreCollateralRequest(f"source lineage is missing input hashes: {absent}")
    payload = {
        "label": label,
        "source_sha256": {name: source_hashes[name] for name in source_names},
        "request": request_fields,
    }
    return _stable_sha256(payload)


def _identity_sha256(identity: ScenarioIdentity) -> str:
    return _stable_sha256({
        "run_id": identity.run_id,
        "base_currency": identity.base_currency,
        "measure_currency": identity.measure_currency,
        "measure": identity.measure,
        "clock_reference_date": identity.clock_reference_date.isoformat(),
        "day_counter": identity.day_counter,
        "path_ids": identity.path_ids,
    })


def _stable_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return sha256(encoded).hexdigest()


__all__ = [
    "GeneratedOutputArtifact", "SourceCubeLineage", "SourcePrerequisite", "SourceRunBinding",
    "SOURCE_MARKET_REFERENCE_KEYS", "VerifiedSourceRunEvidence",
]
