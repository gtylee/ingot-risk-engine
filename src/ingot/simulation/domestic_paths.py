"""Typed paths generated under the domestic bank-account measure."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ingot.scenario_identity import ScenarioIdentity
from .grid import SimulationGrid


DOMESTIC_BANK_ACCOUNT = "DOMESTIC_BANK_ACCOUNT"


@dataclass(frozen=True, slots=True)
class DomesticGaussianPaths:
    grid: SimulationGrid
    identity: ScenarioIdentity
    foreign_currency: str
    rate_domestic: np.ndarray
    rate_foreign: np.ndarray
    log_domestic_account: np.ndarray
    log_foreign_account: np.ndarray
    log_fx_spot: np.ndarray
    model_fingerprints: tuple[str, str]
    curve_fingerprints: tuple[str, str]
    model_spec_fingerprint: str
    stream_algorithm: str
    stream_seed: int

    def __post_init__(self):
        if (self.identity.measure != DOMESTIC_BANK_ACCOUNT
                or self.identity.base_currency != self.identity.measure_currency
                or self.identity.clock_reference_date != self.grid.calendar_dates[0]
                or self.identity.day_counter != self.grid.model_clock
                or len(self.foreign_currency) != 3
                or self.foreign_currency == self.identity.measure_currency):
            raise ValueError("domestic path identity, currency, or clock mismatch")
        shape = (len(self.grid.model_times), len(self.identity.path_ids))
        for name in ("rate_domestic", "rate_foreign", "log_domestic_account",
                     "log_foreign_account", "log_fx_spot"):
            array = np.array(getattr(self, name), dtype=float, copy=True)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"{name} must be a finite [date,path] array")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if (np.any(self.rate_domestic[0] != 0) or np.any(self.rate_foreign[0] != 0)
                or np.any(self.log_domestic_account[0] != 0)
                or np.any(self.log_foreign_account[0] != 0)):
            raise ValueError("fresh domestic paths require zero initial rates and accounts")
        if len(self.model_fingerprints) != 2 or len(self.curve_fingerprints) != 2:
            raise ValueError("both currency fingerprints are required")

    @property
    def domestic_currency(self) -> str:
        return self.identity.measure_currency

    @property
    def fx_pair(self) -> str:
        return f"{self.foreign_currency}/{self.domestic_currency}"

    @property
    def fx_spot(self) -> np.ndarray:
        return np.exp(self.log_fx_spot)

    @property
    def domestic_deflator(self) -> np.ndarray:
        return np.exp(-self.log_domestic_account)
