"""Bind synthetic obligor curves and recovery to one netting set."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.collateral.types import CollateralizedCloseoutPaths
from ingot.exposure.kernels import CreditInputs, NumerairePaths
from ingot.exposure.lifecycle_credit import BoundNettingCredit, integrate_bound_closeout_credit
from ingot.scenario_identity import ScenarioIdentity
from .curves import HazardRateNodes, SurvivalProbabilityNodes

CreditCurve = HazardRateNodes | SurvivalProbabilityNodes


@dataclass(frozen=True)
class NettingCreditConfig:
    netting_set: str
    currency: str
    identity: ScenarioIdentity
    counterparty_obligor: str
    own_obligor: str
    counterparty_curve: CreditCurve
    own_curve: CreditCurve
    counterparty_recovery: float
    own_recovery: float
    provenance: str
    source_kind: str = "synthetic_nodes"

    def __post_init__(self):
        if self.source_kind != "synthetic_nodes":
            raise ValueError("only explicit synthetic credit nodes are supported")
        if not isinstance(self.identity, ScenarioIdentity):
            raise TypeError("scenario identity is required")
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("netting set is required")
        code = self.currency.upper() if isinstance(self.currency, str) else ""
        if code != self.identity.base_currency or code != self.identity.measure_currency:
            raise ValueError("credit currency must match scenario base and measure currency")
        if (not isinstance(self.counterparty_obligor, str) or not self.counterparty_obligor.strip()
                or not isinstance(self.own_obligor, str) or not self.own_obligor.strip()
                or self.counterparty_obligor == self.own_obligor):
            raise ValueError("distinct obligors are required")
        for role, curve in ((self.counterparty_obligor, self.counterparty_curve),
                            (self.own_obligor, self.own_curve)):
            if not isinstance(curve, (HazardRateNodes, SurvivalProbabilityNodes)):
                raise TypeError("typed synthetic credit curve is required")
            if curve.obligor != role or curve.reference_date != self.identity.clock_reference_date:
                raise ValueError("credit curve obligor and reference date must match binding")
        if self.counterparty_curve.day_counter != self.own_curve.day_counter:
            raise ValueError("counterparty and own credit day counts must match")
        for value in (self.counterparty_recovery, self.own_recovery):
            if not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("recovery must lie in [0, 1]")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("credit configuration provenance is required")
        object.__setattr__(self, "currency", code)


def bound_credit_from_config(config: NettingCreditConfig,
                             default_dates: tuple[date, ...]) -> BoundNettingCredit:
    """Sample survival at exact default dates; existing adapter takes decrements."""
    if not isinstance(config, NettingCreditConfig):
        raise TypeError("typed netting credit configuration is required")
    dates = (config.identity.clock_reference_date,) + tuple(default_dates)
    provenance = (f"synthetic_nodes:{config.provenance};"
                  f"counterparty={config.counterparty_obligor}:{config.counterparty_curve.provenance};"
                  f"own={config.own_obligor}:{config.own_curve.provenance}")
    credit = CreditInputs(
        dates, tuple(config.counterparty_curve.survival(d) for d in dates),
        tuple(config.own_curve.survival(d) for d in dates),
        config.counterparty_recovery, config.own_recovery,
        config.counterparty_curve.day_counter, provenance,
    )
    return BoundNettingCredit(config.netting_set, config.currency, config.identity,
                              config.counterparty_obligor, config.own_obligor, credit)


def integrate_configured_closeout_credit(raw: CollateralizedCloseoutPaths,
                                        numeraires: NumerairePaths,
                                        config: NettingCreditConfig):
    """Use the existing single-deflation raw closeout credit adapter."""
    if not isinstance(raw, CollateralizedCloseoutPaths):
        raise TypeError("raw closeout paths are required")
    return integrate_bound_closeout_credit(raw, numeraires,
                                           bound_credit_from_config(config, raw.default_dates))
