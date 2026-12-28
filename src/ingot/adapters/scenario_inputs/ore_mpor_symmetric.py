"""Pinned ORE lagged collateral conventions in native stored-cube coordinates.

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

from ingot.collateral.ore_margin_account import MARGIN_REPLAY_MODES, replay_margin_account
from ingot.collateral.ore_request_types import NettingSetTerms
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DeflatedExposureProfiles, DiscountedMarkCube, NettingAssignments
from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True)
class OreSymmetricDefaultExposure:
    """Stored default-date exposures and collateral on observed dates only."""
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
    calculation_type: str = "Symmetric"

    def __post_init__(self):
        if (self.default_dates != self.profiles.dates[1:]
                or self.identity != self.profiles.identity
                or len(self.expected_collateral) != len(self.profiles.dates)
                or len(self.stored_exposure) != len(self.default_dates)
                or len(self.settled_collateral) != len(self.default_dates)
                or not self.netting_set
                or self.calculation_type not in MARGIN_REPLAY_MODES
                or self.convention != _convention(self.calculation_type)):
            raise ValueError("ORE symmetric exposure must retain its complete observed-date axes")
        for values in (self.stored_exposure, self.settled_collateral):
            if (any(len(row) != len(self.identity.path_ids) for row in values)
                    or not np.isfinite(values).all()):
                raise ValueError("ORE symmetric exposure must retain finite ordered path arrays")


def _convention(calculation_type):
    return {
        "Symmetric": "ore_symmetric_lagged_collateral_stored_default_cube",
        "AsymmetricCVA": "ore_asymmetric_cva_stored_default_cube",
        "AsymmetricDVA": "ore_asymmetric_dva_stored_default_cube",
        "NoLag": "ore_nolag_sticky_closeout_default_cube",
    }[calculation_type]


def ore_symmetric_default_exposure(
    cube: DiscountedMarkCube,
    assignments: NettingAssignments,
    terms: NettingSetTerms,
    remuneration: PathwiseFixingLedger,
    *,
    maturity: date,
    quantile: float,
    calculation_type: str = "Symmetric",
    closeout_cube: DiscountedMarkCube | None = None,
    gap_cashflows: np.ndarray | None = None,
) -> OreSymmetricDefaultExposure:
    """Replay source cash VM in ORE stored default-date cube coordinates.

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
    if calculation_type not in MARGIN_REPLAY_MODES:
        raise UnsupportedInputError("unsupported stored-default-cube calculation type")
    if calculation_type == "NoLag":
        if (not isinstance(closeout_cube, DiscountedMarkCube)
                or closeout_cube.trade_ids != cube.trade_ids
                or closeout_cube.dates != cube.dates
                or closeout_cube.path_ids != cube.path_ids
                or closeout_cube.identity != cube.identity
                or closeout_cube.currency != cube.currency
                or closeout_cube.clock_id != cube.clock_id):
            raise UnsupportedInputError("NoLag requires paired deflated closeout marks on the exact default axes")
    elif closeout_cube is not None:
        raise UnsupportedInputError("paired closeout marks are supported only for NoLag")
    if terms.independent_amount_type != "FIXED":
        raise UnsupportedInputError("native stored-cube ledger requires fixed independent amount")
    if terms.eligible_collateral_currencies != (terms.currency,):
        raise UnsupportedInputError("native ledger requires cash collateral in the CSA currency")
    if not terms.active or not terms.bilateral:
        raise UnsupportedInputError("native ledger requires active bilateral CSA")
    lag = terms.margin_period_days
    trades = [i for i, net in enumerate(assignments.netting_sets) if net == terms.netting_set_id]
    if not trades:
        raise UnsupportedInputError("source portfolio has no trades assigned to the selected netting set")
    # Native FloatNPVCube storage precedes all collateral and exposure calculations.
    default_marks = np.sum(np.asarray(cube.values, dtype=np.float32)[trades], axis=0, dtype=float).T
    # Native stores closeout NPVs in FloatNPVCube before CubeInterpretation
    # divides each trade by its paired default-date numeraire. Preserve those
    # per-trade ratios in float64 through netting (no second float32 rounding).
    marks = (default_marks if closeout_cube is None else
             np.sum(np.asarray(closeout_cube.values, dtype=float)[trades], axis=0, dtype=float).T)
    rates = np.asarray(remuneration.rates, dtype=float)
    fx = (np.asarray(remuneration.collateral_fx.rates, dtype=float)
          if remuneration.collateral_fx else np.ones_like(marks))
    if not np.all(marks[0] == marks[0, 0]):
        raise UnsupportedInputError("opening stored netting mark must be path-independent")
    asof, last = cube.dates[0], cube.dates[-1]
    account_end = min(maturity, last) + timedelta(days=lag)
    days = np.asarray([(day - asof).days for day in cube.dates], dtype=int)
    npaths = len(cube.path_ids)
    settled = replay_margin_account(
        terms, default_marks, fx, rates, days, (account_end - asof).days,
        calculation_type=calculation_type,
    )
    values = marks - settled
    if gap_cashflows is not None:
        gap = np.asarray(gap_cashflows, dtype=float)
        if gap.shape != values[1:].shape or not np.isfinite(gap).all():
            raise UnsupportedInputError("stored MPOR cashflows must match the exact future date/path axes")
        values[1:] += gap
    # Native t0 report uses uncollateralised NPV in the absence of a supplied
    # opening balance, but its ExpectedCollateral column uses full t0 NPV.
    values[0] = default_marks[0]
    epe = np.maximum(values, 0).mean(axis=1)
    ene = np.maximum(-values, 0).mean(axis=1)
    pfe_index = floor(quantile * (npaths - 1) + .5)
    pfe = np.maximum(np.sort(values, axis=1)[:, pfe_index], 0)
    expected = np.mean(settled, axis=1)
    expected[0] = default_marks[0, 0]
    profiles = DeflatedExposureProfiles(cube.dates, tuple(epe), tuple(ene), tuple(pfe),
                                         cube.currency, cube.clock_id, cube.path_ids, cube.identity)
    return OreSymmetricDefaultExposure(cube.identity, terms.netting_set_id, cube.dates[1:],
                                        tuple(map(tuple, values[1:])), tuple(map(tuple, settled[1:])),
                                        profiles, tuple(expected), maturity, account_end,
                                        _convention(calculation_type), calculation_type)
