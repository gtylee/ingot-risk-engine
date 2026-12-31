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

import numpy as np

from ingot.collateral.ore_margin_account import MARGIN_REPLAY_MODES, replay_margin_account
from ingot.collateral.ore_request_types import NettingSetTerms, OpeningVariationMargin
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DeflatedExposureProfiles, DiscountedMarkCube, NettingAssignments
from ingot.exposure.array_storage import Float64Array
from ingot.exposure.pfe import native_pfe_order_statistic, native_pfe_rank, native_pfe_from_path_slabs
from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True, init=False)
class OreSymmetricDefaultExposure:
    """Stored default-date exposures and collateral on observed dates only."""
    identity: ScenarioIdentity
    netting_set: str
    default_dates: tuple[date, ...]
    _stored_exposure: Float64Array
    _settled_collateral: Float64Array
    profiles: DeflatedExposureProfiles
    expected_collateral: tuple[float, ...]
    maturity: date
    account_end: date
    convention: str = "ore_symmetric_lagged_collateral_stored_default_cube"
    calculation_type: str = "Symmetric"

    def __init__(self, identity, netting_set, default_dates, stored_exposure,
                 settled_collateral, profiles, expected_collateral, maturity, account_end,
                 convention="ore_symmetric_lagged_collateral_stored_default_cube",
                 calculation_type="Symmetric"):
        if (default_dates != profiles.dates[1:]
                or identity != profiles.identity
                or len(expected_collateral) != len(profiles.dates)
                or not netting_set
                or calculation_type not in MARGIN_REPLAY_MODES
                or convention != _convention(calculation_type)):
            raise ValueError("ORE symmetric exposure must retain its complete observed-date axes")
        shape = (len(default_dates), len(identity.path_ids))
        object.__setattr__(self, "_stored_exposure", Float64Array.from_values(
            stored_exposure, shape, name="stored default exposure"))
        object.__setattr__(self, "_settled_collateral", Float64Array.from_values(
            settled_collateral, shape, name="settled collateral"))
        object.__setattr__(self, "identity", identity)
        object.__setattr__(self, "netting_set", netting_set)
        object.__setattr__(self, "default_dates", default_dates)
        object.__setattr__(self, "profiles", profiles)
        object.__setattr__(self, "expected_collateral", expected_collateral)
        object.__setattr__(self, "maturity", maturity)
        object.__setattr__(self, "account_end", account_end)
        object.__setattr__(self, "convention", convention)
        object.__setattr__(self, "calculation_type", calculation_type)

    @property
    def stored_exposure_array(self) -> np.ndarray:
        """Read-only native numerical view, without boxing path matrices."""
        return self._stored_exposure.array

    @property
    def settled_collateral_array(self) -> np.ndarray:
        return self._settled_collateral.array

    @property
    def stored_exposure(self) -> tuple[tuple[float, ...], ...]:
        """Legacy tuple interface for external callers."""
        return tuple(map(tuple, self.stored_exposure_array.tolist()))

    @property
    def settled_collateral(self) -> tuple[tuple[float, ...], ...]:
        return tuple(map(tuple, self.settled_collateral_array.tolist()))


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
    opening_vm: OpeningVariationMargin | None = None,
    opening_im: float = 0.0,
) -> OreSymmetricDefaultExposure:
    """Replay source cash VM in ORE stored default-date cube coordinates.

    Like native FloatNPVCube, marks round to float32 before netting. The account
    accrues the selected pathwise source index (next simulation update between
    observations), settles due transfers, and issues a signed call against its
    current balance plus outstanding transfers. A portfolio's account closes
    the day after min(maturity, last simulated date)+MPOR. As-of exposure
    subtracts any explicit opening VM in the reporting and CSA currency.
    The reported as-of expected collateral remains the full netting NPV.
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
    if opening_vm is not None and (
            not isinstance(opening_vm, OpeningVariationMargin)
            or opening_vm.netting_set_id != terms.netting_set_id
            or opening_vm.currency != terms.currency):
        raise UnsupportedInputError("opening variation margin must match the active netting set and CSA currency")
    if not np.isfinite(opening_im):
        raise UnsupportedInputError("opening initial margin must be finite")
    if opening_im != 0.0 and opening_vm is not None and opening_vm.amount != 0.0:
        raise UnsupportedInputError(
            "nonzero opening IM requires zero opening VM in the supported source scope")
    if terms.currency != cube.currency and (
            remuneration.collateral_fx is None
            or remuneration.collateral_fx.currency != terms.currency
            or remuneration.collateral_fx.identity != cube.identity):
        raise UnsupportedInputError("foreign opening variation margin requires bound collateral FX paths")
    opening_amount = opening_vm.amount if opening_vm is not None else 0.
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
    settled = replay_margin_account(
        terms, default_marks, fx, rates, days, (account_end - asof).days,
        calculation_type=calculation_type, opening_vm=opening_amount,
    )
    values = marks - settled
    if gap_cashflows is not None:
        gap = np.asarray(gap_cashflows, dtype=float)
        if gap.shape != values[1:].shape or not np.isfinite(gap).all():
            raise UnsupportedInputError("stored MPOR cashflows must match the exact future date/path axes")
        values[1:] += gap
    opening_fx = fx[0] if opening_vm is not None or opening_im != 0.0 else 1.0
    values[0] = default_marks[0] - (opening_amount + opening_im) * opening_fx
    epe = np.maximum(values, 0).mean(axis=1)
    ene = np.maximum(-values, 0).mean(axis=1)
    # ORE's opening IM adjustment is one-sided: it reduces positive exposure
    # and PFE at as-of, but does not reduce the counterparty's negative
    # exposure. Keep ENE on the opening NPV/VM balance, without IM.
    ene[0] = np.maximum(-(default_marks[0] - opening_amount * opening_fx), 0).mean()
    # For a high-tail/low-tail statistic, bound the scratch array in the
    # common larger path runs. The slabs are slices of the actual signed
    # post-VM/post-gap exposure, never separate batch PFE estimates.
    npaths = values.shape[1]
    rank = native_pfe_rank(npaths, quantile)
    slab_paths = 256
    if min(rank + 1, npaths - rank) + slab_paths < npaths // 2:
        pfe = native_pfe_from_path_slabs(
            (values[:, start:start + slab_paths] for start in range(0, npaths, slab_paths)),
            npaths, quantile)
    else:
        pfe = native_pfe_order_statistic(values, quantile, path_axis=1)
    expected = np.mean(settled, axis=1)
    expected[0] = default_marks[0, 0]
    profiles = DeflatedExposureProfiles(cube.dates, tuple(epe), tuple(ene), tuple(pfe),
                                         cube.currency, cube.clock_id, cube.path_ids, cube.identity)
    return OreSymmetricDefaultExposure(cube.identity, terms.netting_set_id, cube.dates[1:],
                                        values[1:], settled[1:],
                                        profiles, tuple(expected), maturity, account_end,
                                        _convention(calculation_type), calculation_type)
