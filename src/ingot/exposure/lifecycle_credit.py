"""Bind netting-set obligors and exact survival increments to raw closeout."""
from __future__ import annotations

from dataclasses import dataclass, replace

from ingot.collateral.types import CollateralizedCloseoutPaths
from ingot.scenario_identity import ScenarioIdentity
from .closeout import (CloseoutCreditAdjustment, DefaultProbabilityIncrements,
                       deflate_closeout_paths, integrate_closeout_credit)
from .kernels import CreditInputs, NumerairePaths


@dataclass(frozen=True)
class BoundNettingCredit:
    netting_set: str
    currency: str
    identity: ScenarioIdentity
    counterparty_obligor: str
    own_obligor: str
    credit: CreditInputs

    def __post_init__(self):
        if not isinstance(self.identity, ScenarioIdentity) or not isinstance(self.credit, CreditInputs):
            raise TypeError("scenario identity and typed credit inputs are required")
        if (not isinstance(self.netting_set, str) or not self.netting_set.strip()
                or not isinstance(self.counterparty_obligor, str) or not self.counterparty_obligor.strip()
                or not isinstance(self.own_obligor, str) or not self.own_obligor.strip()
                or self.counterparty_obligor == self.own_obligor):
            raise ValueError("netting set and distinct obligors are required")
        code = self.currency.upper() if isinstance(self.currency, str) else ""
        if (code != self.identity.base_currency or code != self.identity.measure_currency
                or self.credit.clock_id != self.identity.day_counter
                or self.credit.dates[0] != self.identity.clock_reference_date):
            raise ValueError("credit currency and clock must match scenario identity")
        if self.credit.counterparty_survival[0] != 1.0 or self.credit.own_survival[0] != 1.0:
            raise ValueError("synthetic survival curves must begin at one on the reference date")
        object.__setattr__(self, "currency", code)


def integrate_bound_closeout_credit(
    raw: CollateralizedCloseoutPaths,
    numeraires: NumerairePaths,
    bound: BoundNettingCredit,
) -> CloseoutCreditAdjustment:
    """Use exact survival decrements at t and the existing N(tau) integrator."""
    if not isinstance(raw, CollateralizedCloseoutPaths) or not isinstance(bound, BoundNettingCredit):
        raise TypeError("raw closeout paths and bound netting credit are required")
    if raw.identity != bound.identity or raw.currency != bound.currency or raw.netting_set != bound.netting_set:
        raise ValueError("closeout identity, currency and netting set must match bound credit")
    if bound.credit.dates != (bound.identity.clock_reference_date,) + raw.default_dates:
        raise ValueError("survival dates must exactly match reference and default dates t")
    cp = DefaultProbabilityIncrements(
        raw.default_dates,
        tuple(a - b for a, b in zip(bound.credit.counterparty_survival,
                                    bound.credit.counterparty_survival[1:])),
        bound.counterparty_obligor, "counterparty", bound.identity,
    )
    own = DefaultProbabilityIncrements(
        raw.default_dates,
        tuple(a - b for a, b in zip(bound.credit.own_survival,
                                    bound.credit.own_survival[1:])),
        bound.own_obligor, "own", bound.identity,
    )
    deflated = deflate_closeout_paths(raw, numeraires, cp, own)
    result = integrate_closeout_credit(
        deflated, counterparty_recovery=bound.credit.counterparty_recovery,
        own_recovery=bound.credit.own_recovery,
    )
    return replace(result, credit_provenance=bound.credit.provenance)
