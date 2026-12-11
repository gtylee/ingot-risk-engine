"""NoLag collateral exposure from explicit default/closeout cube depths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import floor

import numpy as np

from ingot.adapters.scenario_inputs.ore_mpor_depth import MporDefaultCloseoutPair
from ingot.collateral.ore_margin_account import replay_margin_account
from ingot.collateral.ore_request_types import NettingSetTerms
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DeflatedExposureProfiles, NettingAssignments, NumerairePaths


@dataclass(frozen=True, slots=True)
class MporNoLagNettingExposure:
    """Default-date collateral state against explicit paired closeout marks."""

    netting_set: str
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    closeout_exposure: tuple[tuple[float, ...], ...]
    settled_collateral: tuple[tuple[float, ...], ...]
    profiles: DeflatedExposureProfiles
    expected_collateral: tuple[float, ...]
    maturity: date
    source_pair: MporDefaultCloseoutPair
    calculation_type: str = "NoLag"
    mpor_mode: str = "StickyDate"
    cashflow_mode: str = "NonePay"

    def __post_init__(self):
        if (self.calculation_type != "NoLag" or self.mpor_mode != "StickyDate"
                or self.cashflow_mode != "NonePay" or not self.netting_set
                or self.default_dates != self.profiles.dates[1:]
                or len(self.closeout_dates) != len(self.default_dates)
                or len(self.closeout_exposure) != len(self.default_dates)
                or len(self.settled_collateral) != len(self.default_dates)
                or len(self.expected_collateral) != len(self.profiles.dates)
                or self.source_pair.default_marks.identity != self.profiles.identity
                or any(len(row) != len(self.profiles.path_ids)
                       for row in (*self.closeout_exposure, *self.settled_collateral))):
            raise ValueError("NoLag exposure must preserve paired closeout and default-date axes")


def ore_sticky_nolag_closeout_exposure(
    pair: MporDefaultCloseoutPair,
    assignments: NettingAssignments,
    terms: NettingSetTerms,
    remuneration: PathwiseFixingLedger,
    numeraires: NumerairePaths,
    *, maturity: date, quantile: float,
) -> MporNoLagNettingExposure:
    """Use default marks for zero-delay margin calls and depth-one marks for exposure.

    StickyDate/NonePay embeds intervening coupon treatment in the paired native
    closeout value; no separate gap-flow ledger is applied here.
    """
    cube = pair.default_marks
    if (pair.calculation_type != "NoLag" or pair.mpor_mode != "StickyDate"
            or pair.cashflow_mode != "NonePay"):
        raise UnsupportedInputError("only source StickyDate/NonePay/NoLag depth pairs are supported")
    if (not isinstance(assignments, NettingAssignments) or assignments.trade_ids != cube.trade_ids
            or not isinstance(terms, NettingSetTerms) or not terms.active or not terms.bilateral
            or terms.netting_set_id not in assignments.netting_sets
            or not isinstance(remuneration, PathwiseFixingLedger)
            or not isinstance(numeraires, NumerairePaths)
            or remuneration.identity != cube.identity or numeraires.identity != cube.identity
            or remuneration.update_dates != cube.dates or numeraires.dates != cube.dates
            or remuneration.path_ids != cube.path_ids or numeraires.path_ids != cube.path_ids
            or terms.currency != cube.currency and remuneration.collateral_fx is None
            or remuneration.currency != terms.currency
            or type(maturity) is not date or not np.isfinite(quantile) or not 0 <= quantile <= 1):
        raise UnsupportedInputError("NoLag pair, active CSA, remuneration, or scenario axes differ")
    selected = [i for i, net in enumerate(assignments.netting_sets) if net == terms.netting_set_id]
    if not selected:
        raise UnsupportedInputError("active CSA netting set has no paired marks")
    default_values = np.sum(np.asarray(cube.values, dtype=np.float32)[selected], axis=0,
                            dtype=np.float64).T
    closeout_deflated = pair.closeout_deflated_at_default(numeraires).values
    closeout_values = np.sum(closeout_deflated[selected], axis=0, dtype=np.float64).T
    asof, dates = cube.dates[0], cube.dates
    days = np.asarray([(day - asof).days for day in dates], dtype=int)
    fx = (np.asarray(remuneration.collateral_fx.rates, dtype=float)
          if remuneration.collateral_fx is not None else np.ones_like(default_values))
    end = min(maturity, dates[-1]) + timedelta(days=terms.margin_period_days)
    settled = replay_margin_account(
        terms, default_values, fx, np.asarray(remuneration.rates, dtype=float), days,
        (end - asof).days, calculation_type="NoLag",
    )
    exposure = closeout_values - settled[1:]
    t0 = default_values[0]
    full_exposure = np.concatenate((t0[None, :], exposure), axis=0)
    epe = np.maximum(full_exposure, 0.).mean(axis=1)
    ene = np.maximum(-full_exposure, 0.).mean(axis=1)
    pfe_index = floor(quantile * (len(cube.path_ids) - 1) + .5)
    pfe = np.maximum(np.sort(full_exposure, axis=1)[:, pfe_index], 0.)
    expected = np.mean(np.concatenate((t0[None, :], settled[1:]), axis=0), axis=1)
    profiles = DeflatedExposureProfiles(cube.dates, tuple(epe), tuple(ene), tuple(pfe),
        cube.currency, cube.clock_id, cube.path_ids, cube.identity)
    return MporNoLagNettingExposure(terms.netting_set_id, pair.closeout_depth.default_dates,
        pair.closeout_depth.closeout_dates, tuple(map(tuple, exposure)),
        tuple(map(tuple, settled[1:])), profiles, tuple(expected), maturity, pair)
