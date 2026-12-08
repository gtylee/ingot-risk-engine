"""Pinned ORE Symmetric collateral convention in native stored-cube coordinates.

The historical ORE Symmetric calculation delays collateral by MPOR and uses
*default-date*, already numeraire-deflated NPV cube values, not future raw
closeout marks. It subtracts the account balance directly in these coordinates.
This adapter deliberately keeps that convention out of the general economic
raw-mark closeout kernel (which is a different valuation method).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import floor

import numpy as np

from ingot.collateral.ore_request_types import NettingSetTerms
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DeflatedExposureProfiles, DiscountedMarkCube, NettingAssignments
from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True)
class OreSymmetricDefaultExposure:
    """Stored cube exposures and their lagged collateral on observed dates only."""
    identity: ScenarioIdentity
    netting_set: str
    default_dates: tuple[date, ...]
    stored_exposure: tuple[tuple[float, ...], ...]
    settled_collateral: tuple[tuple[float, ...], ...]
    profiles: DeflatedExposureProfiles
    expected_collateral: tuple[float, ...]
    maturity: date
    account_end: date
    convention: str = "ore_symmetric_lagged_collateral_stored_default_cube"

    def __post_init__(self):
        if (self.default_dates != self.profiles.dates[1:]
                or self.identity != self.profiles.identity
                or len(self.expected_collateral) != len(self.profiles.dates)
                or len(self.stored_exposure) != len(self.default_dates)
                or len(self.settled_collateral) != len(self.default_dates)
                or not self.netting_set
                or self.convention != "ore_symmetric_lagged_collateral_stored_default_cube"):
            raise ValueError("ORE symmetric exposure must retain its complete observed-date axes")
        for values in (self.stored_exposure, self.settled_collateral):
            if (any(len(row) != len(self.identity.path_ids) for row in values)
                    or not np.isfinite(values).all()):
                raise ValueError("ORE symmetric exposure must retain finite ordered path arrays")


def ore_symmetric_default_exposure(
    cube: DiscountedMarkCube,
    assignments: NettingAssignments,
    terms: NettingSetTerms,
    remuneration: PathwiseFixingLedger,
    *,
    maturity: date,
    quantile: float,
) -> OreSymmetricDefaultExposure:
    """Replay source daily cash VM using ORE's legacy symmetric convention.

    Like native FloatNPVCube, marks round to float32 before netting. The account
    accrues the selected pathwise source index (next simulation update between
    observations), settles due transfers, and issues a signed call against its
    current balance plus outstanding transfers. A portfolio's account closes
    the day after min(maturity, last simulated date)+MPOR. Ordinary as-of
    exposure uses the source's no-external-opening-balance convention. No
    marks or cashflows outside the producer horizon are used.
    """
    if not isinstance(cube, DiscountedMarkCube):
        raise TypeError("source default-date deflated cube required")
    if not isinstance(remuneration, PathwiseFixingLedger):
        raise TypeError("source pathwise remuneration ledger required")
    if (cube.trade_ids != assignments.trade_ids
            or remuneration.identity != cube.identity
            or remuneration.update_dates != cube.dates
            or remuneration.currency != terms.currency
            or ((terms.currency != cube.currency) != (remuneration.collateral_fx is not None))
            or not np.isfinite(quantile) or not 0 <= quantile <= 1
            or type(maturity) is not date or maturity < cube.dates[0]):
        raise UnsupportedInputError("ORE symmetric source cube, CSA, rates or maturity axes differ")
    if terms.call_frequency != "1D" or terms.post_frequency != "1D":
        raise UnsupportedInputError("native symmetric ledger currently requires source daily call and post frequency")
    # Keep the source's directional pay/receive MTA here rather than adapting
    # to CsaTerms, whose generic legacy contract has one symmetric MTA. This
    # matters for the native-valid mixed CCS/IRS case (e.g. EUR100k pay and
    # EUR200k receive); collapsing them changes the daily collateral ledger.
    if terms.independent_amount_held != 0.0:
        raise UnsupportedInputError("native symmetric ledger does not yet support independent amount")
    if terms.eligible_collateral_currencies != (terms.currency,):
        raise UnsupportedInputError("native symmetric ledger requires same-currency cash collateral")
    if not terms.active or not terms.bilateral:
        raise UnsupportedInputError("native symmetric ledger requires active bilateral CSA")
    lag = terms.margin_period_days
    if lag <= 0:
        raise UnsupportedInputError("source Symmetric MPOR route requires positive transfer lag")
    trades = [i for i, net in enumerate(assignments.netting_sets) if net == terms.netting_set_id]
    if not trades:
        raise UnsupportedInputError("source portfolio has no trades assigned to the selected netting set")
    # Native FloatNPVCube storage precedes all collateral and exposure calculations.
    marks = np.sum(np.asarray(cube.values, dtype=np.float32)[trades], axis=0, dtype=float).T
    rates = np.asarray(remuneration.rates, dtype=float)
    fx = (np.asarray(remuneration.collateral_fx.rates, dtype=float)
          if remuneration.collateral_fx else np.ones_like(marks))
    if not np.all(marks[0] == marks[0, 0]):
        raise UnsupportedInputError("opening stored netting mark must be path-independent")
    asof, last = cube.dates[0], cube.dates[-1]
    account_end = min(maturity, last) + timedelta(days=lag)
    days = np.asarray([(day - asof).days for day in cube.dates], dtype=int)
    row_for_day = {int(value): row for row, value in enumerate(days)}
    opening = terms.initial_collateral_from_t0_mark(float(marks[0, 0]), value_date=asof)
    npaths = len(cube.path_ids)
    vm = np.full(npaths, opening.initial_vm)
    pending = np.zeros(npaths)
    queue: dict[int, np.ndarray] = {}
    settled = np.zeros_like(marks)
    settled[0] = vm * fx[0]
    # Native initializes account with base t0 PV, then issues t0 margin
    # against PV converted to CSA units; settlement is lagged.
    initial_target = (np.maximum(marks[0] / fx[0] - terms.threshold_receive, 0.)
                      - np.maximum(-marks[0] / fx[0] - terms.threshold_pay, 0.))
    initial_transfer = initial_target - vm
    initial_mta = np.where(initial_transfer >= 0, terms.minimum_transfer_amount_receive, terms.minimum_transfer_amount_pay)
    initial_transfer = np.where(np.abs(initial_transfer) >= initial_mta, initial_transfer, 0.)
    queue[lag] = initial_transfer
    pending += initial_transfer
    # Only run to the last sourced observation, even if the collateral account
    # would remain open beyond it. Subsequent transfers cannot affect this slice.
    for offset in range(1, days[-1] + 1):
        day = asof + timedelta(days=offset)
        if day > account_end:
            break
        row = int(np.searchsorted(days, offset, side="left"))
        effective_rate = rates[row] - np.where(vm >= 0.0, terms.remuneration_spread_receive,
                                                terms.remuneration_spread_pay)
        if np.any(effective_rate <= -365):
            raise UnsupportedInputError("source collateral daily accrual factor is not positive")
        vm *= 1.0 + effective_rate / 365.0
        due = queue.pop(offset, None)
        if due is not None:
            vm += due
            pending -= due
        target = (np.maximum(marks[row] / fx[row] - terms.threshold_receive, 0.0)
                  - np.maximum(-marks[row] / fx[row] - terms.threshold_pay, 0.0))
        transfer = target - vm - pending
        transfer_mta = np.where(transfer >= 0.0, terms.minimum_transfer_amount_receive,
                                terms.minimum_transfer_amount_pay)
        transfer = np.where(np.abs(transfer) >= transfer_mta, transfer, 0.0)
        queue[offset + lag] = transfer
        pending += transfer
        if offset in row_for_day:
            settled[row_for_day[offset]] = vm * fx[row]
    values = marks - settled
    # Native t0 report uses uncollateralised NPV in the absence of a supplied
    # opening balance, but its ExpectedCollateral column uses full t0 NPV.
    values[0] = marks[0]
    epe = np.maximum(values, 0).mean(axis=1)
    ene = np.maximum(-values, 0).mean(axis=1)
    pfe_index = floor(quantile * (npaths - 1) + .5)
    pfe = np.maximum(np.sort(values, axis=1)[:, pfe_index], 0)
    expected = np.mean(settled, axis=1)
    expected[0] = marks[0, 0]
    profiles = DeflatedExposureProfiles(cube.dates, tuple(epe), tuple(ene), tuple(pfe),
                                         cube.currency, cube.clock_id, cube.path_ids, cube.identity)
    return OreSymmetricDefaultExposure(cube.identity, terms.netting_set_id, cube.dates[1:],
                                        tuple(map(tuple, values[1:])), tuple(map(tuple, settled[1:])),
                                        profiles, tuple(expected), maturity, account_end)
