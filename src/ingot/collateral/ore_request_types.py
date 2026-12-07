"""Immutable contracts for source-bound ORE collateral requests."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from hashlib import sha256
import json
import math
from pathlib import PurePosixPath
import re
from typing import Literal

from ingot.scenario_identity import ScenarioIdentity

from .margin_types import CsaTerms
from .symmetric_types import MporCloseoutHorizon


class UnsupportedOreCollateralRequest(ValueError):
    """An ORE collateral request outside the explicitly parsed profile."""


@dataclass(frozen=True)
class SourcePrerequisite:
    """Named readiness item which XML parsing alone cannot verify."""

    name: str
    availability: str
    source_reference: str
    reason: str


@dataclass(frozen=True)
class InitialCollateralRequirement:
    """Synthetic t0 collateral result in raw base-currency units."""

    netting_set_id: str
    value_date: date
    raw_netting_mark: float
    target_collateral: float
    initial_vm: float
    transfer_amount: float
    transfer_mta: float
    currency: str


@dataclass(frozen=True)
class NettingSetTerms:
    """Parsed active CSA terms without collapsing directional XML fields."""

    netting_set_id: str
    currency: str
    remuneration_index: str
    threshold_pay: float
    threshold_receive: float
    minimum_transfer_amount_pay: float
    minimum_transfer_amount_receive: float
    independent_amount_held: float
    independent_amount_type: str
    call_frequency: str
    post_frequency: str
    margin_period_of_risk: str
    margin_period_days: int
    remuneration_spread_pay: float
    remuneration_spread_receive: float
    eligible_collateral_currencies: tuple[str, ...]
    active: bool = True
    bilateral: bool = True

    def __post_init__(self):
        if not self.netting_set_id or not self.remuneration_index:
            raise ValueError("netting-set ID and remuneration index are required")
        if not self.independent_amount_type:
            raise ValueError("independent amount type is required")
        code = self.currency.upper()
        if len(code) != 3 or not code.isascii() or not code.isalpha():
            raise ValueError("CSA currency must be a three-letter code")
        object.__setattr__(self, "currency", code)
        amounts = (
            self.threshold_pay, self.threshold_receive,
            self.minimum_transfer_amount_pay, self.minimum_transfer_amount_receive,
            self.independent_amount_held, self.remuneration_spread_pay,
            self.remuneration_spread_receive,
        )
        if any(not math.isfinite(float(x)) for x in amounts):
            raise ValueError("CSA amounts and spreads must be finite")
        if any(float(x) < 0 for x in amounts[:5]):
            raise ValueError("CSA thresholds, MTA and independent amount must be non-negative")
        if type(self.margin_period_days) is not int or self.margin_period_days < 0:
            raise ValueError("calendar-day MPOR must be a non-negative integer")
        _period_days(self.call_frequency, "call frequency")
        _period_days(self.post_frequency, "post frequency")
        currencies = tuple(x.upper() for x in self.eligible_collateral_currencies)
        if not currencies or any(len(x) != 3 or not x.isascii() or not x.isalpha() for x in currencies):
            raise ValueError("at least one eligible collateral currency is required")
        if len(set(currencies)) != len(currencies):
            raise ValueError("eligible collateral currencies must be unique")
        object.__setattr__(self, "eligible_collateral_currencies", currencies)

    def call_dates(self, asof_date: date, horizon: date) -> tuple[date, ...]:
        """Generate unadjusted calendar-day call dates after t0 through horizon.

        This uses the configured period only. It does not add a holiday calendar
        or interpolate marks onto those dates.
        """
        if type(asof_date) is not date or type(horizon) is not date or horizon < asof_date:
            raise ValueError("call-date horizon must be a date on or after t0")
        return self._dates_for_frequency(self.call_frequency, asof_date, horizon)

    def post_dates(self, asof_date: date, horizon: date) -> tuple[date, ...]:
        """Generate unadjusted calendar-day posting dates through horizon."""
        return self._dates_for_frequency(self.post_frequency, asof_date, horizon)

    @staticmethod
    def _dates_for_frequency(frequency: str, asof_date: date, horizon: date) -> tuple[date, ...]:
        if type(asof_date) is not date or type(horizon) is not date or horizon < asof_date:
            raise ValueError("event-date horizon must be a date on or after t0")
        step_days = _period_days(frequency, "margin event frequency")
        result = []
        day = asof_date + timedelta(days=step_days)
        while day <= horizon:
            result.append(day)
            day += timedelta(days=step_days)
        return tuple(result)

    def closeout_date(self, default_date: date) -> date:
        return self.closeout_horizon.closeout_date(default_date)

    @property
    def closeout_horizon(self) -> MporCloseoutHorizon:
        return MporCloseoutHorizon(self.margin_period_of_risk, self.margin_period_days)

    def initial_collateral_from_t0_mark(
        self,
        raw_netting_mark: float,
        *,
        value_date: date,
    ) -> InitialCollateralRequirement:
        """Apply signed thresholds and directional MTA to a source t0 mark.

        This is available only when no collateral-balance file is configured.
        The initial transfer is settled at t0; no future or pending transfer is
        inferred from the mark.
        """
        if type(value_date) is not date:
            raise ValueError("t0 value_date must be an exact date")
        value = float(raw_netting_mark)
        if not math.isfinite(value):
            raise ValueError("t0 netting mark must be finite")
        target = max(value - self.threshold_receive, 0.0) - max(-value - self.threshold_pay, 0.0)
        mta = self.minimum_transfer_amount_receive if target > 0 else self.minimum_transfer_amount_pay
        transfer = target if target != 0 and abs(target) >= mta else 0.0
        return InitialCollateralRequirement(
            self.netting_set_id, value_date, value, target, transfer, transfer,
            mta, self.currency,
        )

    def to_kernel_terms(
        self,
        *,
        flat_remuneration_rate: float,
        transfer_settlement_lag_days: int,
    ) -> CsaTerms:
        """Adapt only terms representable by the current scalar VM kernel.

        The caller must provide an explicit flat effective collateral rate.
        Parsed `EUR-EONIA` does not itself provide pathwise remuneration values.
        The source netting XML has no transfer-settlement-lag field, so callers
        must supply that separate convention explicitly; `MarginPeriodOfRisk`
        determines only the default-to-closeout horizon.
        """
        if not self.active or not self.bilateral:
            raise UnsupportedOreCollateralRequest("only active bilateral CSA terms are supported")
        if (self.minimum_transfer_amount_pay != self.minimum_transfer_amount_receive
                or self.remuneration_spread_pay != 0.0
                or self.remuneration_spread_receive != 0.0):
            raise UnsupportedOreCollateralRequest(
                f"netting set {self.netting_set_id} has directional MTA or spread terms not represented by CsaTerms")
        if self.independent_amount_held != 0.0:
            raise UnsupportedOreCollateralRequest(
                f"netting set {self.netting_set_id} has a non-zero independent amount")
        if self.eligible_collateral_currencies != (self.currency,):
            raise UnsupportedOreCollateralRequest(
                f"netting set {self.netting_set_id} has collateral currencies outside same-currency cash support")
        if self.call_frequency != self.post_frequency:
            raise UnsupportedOreCollateralRequest(
                f"netting set {self.netting_set_id} has distinct call/post frequencies not represented by MarginEventSchedule")
        if not math.isfinite(float(flat_remuneration_rate)):
            raise ValueError("flat_remuneration_rate must be finite")
        if type(transfer_settlement_lag_days) is not int or transfer_settlement_lag_days < 0:
            raise ValueError("transfer_settlement_lag_days must be a non-negative integer")
        return CsaTerms(
            threshold_received=self.threshold_receive,
            threshold_posted=self.threshold_pay,
            minimum_transfer_amount=self.minimum_transfer_amount_receive,
            settlement_lag_days=transfer_settlement_lag_days,
            remuneration_rate=float(flat_remuneration_rate),
            currency=self.currency,
        )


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
    def market_source_lineage_sha256(self) -> str:
        """Fingerprint captured producer inputs that declare the market source.

        The current XML adapter captures source XML hashes, not the raw market
        files named by those XML documents. This digest therefore binds the
        declared market configuration; it does not attest to raw market bytes.
        """
        return _request_fingerprint(
            "declared-market-source-lineage",
            self,
            ("producer_ore_xml",),
            {"base_currency": self.producer_base_currency},
        )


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
        if not self.run_id.strip():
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
    """Exact non-empty bytes read from a generated INGOT output artifact.

    The content digest is computed from the supplied bytes and cannot be
    supplied as a readiness string. The caller remains responsible for reading
    these bytes from the output of the identified INGOT run.
    """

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
        if self.identity.run_id.strip() == "":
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
            market_source_lineage_sha256=lineage.market_source_lineage_sha256,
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
        if artifact.sha256 != sha256(artifact.content).hexdigest():
            raise UnsupportedOreCollateralRequest(f"generated {role} content digest is invalid")
        expected_digest = (expected_binding.trade_cube_sha256 if role == "trade_cube"
                           else expected_binding.scenario_data_sha256)
        if artifact.sha256 != expected_digest:
            raise UnsupportedOreCollateralRequest(f"generated {role} bytes do not match the bound artifact digest")


@dataclass(frozen=True)
class OreSymmetricMporRequest:
    """Parsed ORE XVA and CSA request, with unverified runtime prerequisites."""

    asof_date: date
    base_currency: str
    calculation_type: str
    requested_mpor_mode: str | None
    resolved_mpor_mode: str
    mpor_mode_resolution: str
    requested_cashflow_mode: str | None
    resolved_cashflow_mode: str
    cashflow_mode_resolution: str
    pfe_quantile: float
    allocation_method: str
    marginal_allocation_limit: float
    exposure_profiles: bool
    exposure_profiles_by_trade: bool
    cva_requested: bool
    dva_requested: bool
    fva_requested: bool
    collateral_balance_file: str | None
    netting_sets: tuple[NettingSetTerms, ...]
    source_lineage: SourceCubeLineage
    prerequisites: tuple[SourcePrerequisite, ...]

    def netting_set(self, netting_set_id: str) -> NettingSetTerms:
        for terms in self.netting_sets:
            if terms.netting_set_id == netting_set_id:
                return terms
        raise KeyError(f"unknown netting set {netting_set_id!r}")

    def call_dates(self, netting_set_id: str, horizon: date) -> tuple[date, ...]:
        return self.netting_set(netting_set_id).call_dates(self.asof_date, horizon)

    def closeout_date(self, netting_set_id: str, default_date: date) -> date:
        return self.netting_set(netting_set_id).closeout_date(default_date)

    def closeout_horizon(self, netting_set_id: str) -> MporCloseoutHorizon:
        return self.netting_set(netting_set_id).closeout_horizon

    def initial_collateral(self, netting_set_id: str, raw_t0_netting_mark: float) -> InitialCollateralRequirement:
        if self.collateral_balance_file is not None:
            raise UnsupportedOreCollateralRequest(
                "opening collateral from a configured collateralBalancesFile must be loaded explicitly")
        return self.netting_set(netting_set_id).initial_collateral_from_t0_mark(
            raw_t0_netting_mark, value_date=self.asof_date,
        )

    def require_source_prerequisites(self, evidence: VerifiedSourceRunEvidence | None = None) -> None:
        """Fail closed until generated source artifacts and runtime marks exist.

        A typed source-run bundle can satisfy only the cube, scenario-data and
        producer/consumer lineage prerequisites. Daily marks, collateral index
        paths, t0 marks, horizon and allocation inputs still require their own
        typed runtime producers and are never accepted as arbitrary strings.
        """
        if evidence is not None and not isinstance(evidence, VerifiedSourceRunEvidence):
            raise UnsupportedOreCollateralRequest(
                "source prerequisites require VerifiedSourceRunEvidence; truthy strings are not evidence")
        satisfied: set[str] = set()
        if evidence is not None:
            evidence.validate_against(self.source_lineage)
            satisfied = {
                "source_trade_cube_content",
                "source_scenario_data_content",
                "source_run_lineage_verification",
            }
        missing = [item for item in self.prerequisites if item.name not in satisfied]
        if missing:
            detail = "; ".join(
                f"{item.name}={item.availability} ({item.source_reference})"
                for item in missing
            )
            raise UnsupportedOreCollateralRequest(
                "source-bound CSA/MPOR execution is blocked; unavailable prerequisites: " + detail)


def _period_days(value: str, role: str) -> int:
    match = re.fullmatch(r"([1-9][0-9]*)([DW])", value.strip().upper())
    if match is None:
        raise UnsupportedOreCollateralRequest(f"{role} must be a positive calendar-day or week period")
    number = int(match.group(1))
    return number if match.group(2) == "D" else number * 7


__all__ = [
    "GeneratedOutputArtifact", "InitialCollateralRequirement", "NettingSetTerms",
    "OreSymmetricMporRequest", "SourceCubeLineage", "SourcePrerequisite",
    "SourceRunBinding", "UnsupportedOreCollateralRequest", "VerifiedSourceRunEvidence",
]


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
