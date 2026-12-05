"""Result contracts for bounded stochastic source CCS path valuation."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping
import numpy as np
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths

class ExposureCCSPathError(ValueError):
    """The source CCS or supplied path set is outside the bounded route."""

@dataclass(frozen=True, slots=True)
class CCSCashflowPathLedger:
    trade_id: str
    flow_id: str
    kind: str
    payment_date: date
    currency: str
    local_amount: np.ndarray
    paid_amount_eur: np.ndarray

    def __post_init__(self) -> None:
        for name in ("local_amount", "paid_amount_eur"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.ndim != 1 or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite path vector")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.local_amount.shape != self.paid_amount_eur.shape:
            raise ValueError("local and EUR paid flow path axes differ")

@dataclass(frozen=True)
class ExposureCCSPathValues:
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    marks_eur: Mapping[str, np.ndarray]
    paid_eur: Mapping[str, np.ndarray]
    ledger: tuple[CCSCashflowPathLedger, ...]
    model_spec_fingerprint: str
    model_fingerprints: tuple[str, str]
    curve_fingerprints: tuple[str, str]
    projection_curve_fingerprints: tuple[tuple[str, str], ...]
    path_arrays_fingerprint: str
    domestic_deflator: np.ndarray
    source_sha256: tuple[tuple[str, str], ...]
    scope: str = "source_ccs_gaussian_path_exposure_no_native_xva_acceptance"

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.identity.path_ids))
        for name in ("marks_eur", "paid_eur"):
            values = {}
            for key, array in getattr(self, name).items():
                frozen = np.array(array, dtype=float, copy=True)
                if frozen.shape != shape or not np.isfinite(frozen).all():
                    raise ValueError(f"{name}[{key}] must be finite [date,path] values")
                frozen.setflags(write=False)
                values[key] = frozen
            object.__setattr__(self, name, MappingProxyType(values))
        if (not self.dates or self.identity.clock_reference_date != self.dates[0]
                or self.identity.measure != DOMESTIC_BANK_ACCOUNT
                or len(self.model_fingerprints) != 2 or len(self.curve_fingerprints) != 2
                or len(self.projection_curve_fingerprints) != 3
                or {key for key, _ in self.projection_curve_fingerprints} != {
                    "EUR-EURIBOR-3M", "EUR-EURIBOR-6M", "USD-LIBOR-6M"}
                or not self.model_spec_fingerprint or len(self.path_arrays_fingerprint) != 64
                or set(self.marks_eur) != set(self.paid_eur)):
            raise ValueError("CCS path values require the source domestic identity")
        deflator = np.array(self.domestic_deflator, dtype=float, copy=True)
        if deflator.shape != shape or not np.isfinite(deflator).all() or np.any(deflator <= 0):
            raise ValueError("CCS result requires its original positive domestic deflator")
        deflator.setflags(write=False)
        object.__setattr__(self, "domestic_deflator", deflator)
        if any(len(row.local_amount) != len(self.identity.path_ids)
               or len(row.paid_amount_eur) != len(self.identity.path_ids)
               for row in self.ledger):
            raise ValueError("CCS event ledger path axis differs from identity")

    def deflated_gain(self, trade_id: str, paths: DomesticGaussianPaths) -> np.ndarray:
        if (paths.identity != self.identity or paths.grid.calendar_dates != self.dates
                or paths.model_spec_fingerprint != self.model_spec_fingerprint
                or paths.model_fingerprints != self.model_fingerprints
                or paths.curve_fingerprints != self.curve_fingerprints
                or _path_arrays_fingerprint(paths) != self.path_arrays_fingerprint
                or trade_id not in self.marks_eur):
            raise ValueError("CCS gains require the exact priced path arrays and original domestic account")
        gain = self.marks_eur[trade_id] * self.domestic_deflator
        gain = gain + np.cumsum(self.paid_eur[trade_id] * self.domestic_deflator, axis=0)
        gain.setflags(write=False)
        return gain

def _path_arrays_fingerprint(paths: DomesticGaussianPaths) -> str:
    digest = sha256()
    for name in ("rate_domestic", "rate_foreign", "log_domestic_account",
                 "log_foreign_account", "log_fx_spot"):
        values = np.ascontiguousarray(getattr(paths, name), dtype=np.float64)
        digest.update(name.encode("ascii"))
        digest.update(repr(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()
