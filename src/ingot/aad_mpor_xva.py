"""Graph-bearing CVA/DVA on the native exact-date MPOR closeout contract."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import numpy as np

from ingot.aad_collateral import FrozenMporTape, build_frozen_mpor_tape, replay_frozen_mpor
from ingot.collateral import CsaTerms, CloseoutSchedule, GapCashflowPaths, MarginEventSchedule
from ingot.collateral.closeout import collateralized_closeout_paths
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.exposure.closeout import (DefaultProbabilityIncrements, deflate_closeout_paths,
                                     integrate_closeout_credit)
from ingot.exposure.kernels import NumerairePaths
from ingot.numerical.backend import NumericalBackend


@dataclass(frozen=True, slots=True)
class FrozenMporXva:
    """One exact native netting-set/credit contract with frozen CSA choices."""

    tape: FrozenMporTape
    gap: GapCashflowPaths
    numeraires: NumerairePaths
    cp_pd: DefaultProbabilityIncrements
    own_pd: DefaultProbabilityIncrements
    cp_recovery: float
    own_recovery: float

    def __post_init__(self):
        if (not isinstance(self.tape, FrozenMporTape)
                or not isinstance(self.gap, GapCashflowPaths)
                or not isinstance(self.numeraires, NumerairePaths)
                or not isinstance(self.cp_pd, DefaultProbabilityIncrements)
                or not isinstance(self.own_pd, DefaultProbabilityIncrements)):
            raise TypeError("typed frozen MPOR, gap, numeraire and probability objects required")
        dates = self.tape.dates
        default_dates = tuple(dates[i] for i in self.tape.default_indices)
        closeout_dates = tuple(dates[i] for i in self.tape.closeout_indices)
        if (self.numeraires.dates != dates or self.gap.identity != self.numeraires.identity
                or self.gap.identity != self.cp_pd.identity or self.gap.identity != self.own_pd.identity
                or self.gap.default_dates != default_dates or self.gap.closeout_dates != closeout_dates
                or self.cp_pd.dates != default_dates or self.own_pd.dates != default_dates
                or len(self.gap.path_ids) != self.tape.path_count
                or any(t.terms.currency != self.gap.currency for t in self.tape.collateral_tapes)
                or self.cp_pd.role != "counterparty" or self.own_pd.role != "own"
                or self.cp_pd.obligor == self.own_pd.obligor
                or any(not isfinite(r) or not 0 <= r <= 1 for r in (self.cp_recovery, self.own_recovery))):
            raise ValueError("frozen MPOR objective axes, parties or recoveries are inconsistent")


@dataclass(frozen=True, slots=True)
class MporXvaGraph:
    raw_exposure: object
    frozen_collateral: object
    deflated_exposure: object
    cva_by_default: object
    dva_by_default: object
    cva: object
    dva: object


def prepare_mpor_xva(values, margin: MarginEventSchedule, closeout: CloseoutSchedule,
                     terms: CsaTerms, *, gap: GapCashflowPaths, numeraires: NumerairePaths,
                     cp_pd: DefaultProbabilityIncrements, own_pd: DefaultProbabilityIncrements,
                     cp_recovery: float, own_recovery: float, initial_vm: float = 0.0,
                     remuneration_fixings: PathwiseFixingLedger | None = None) -> FrozenMporXva:
    """Validate the complete ordinary ledger/closeout/CVA chain before replay.

    Marks use [date,path] and belong to the already netted CSA currency.
    Credit, recovery, gap accumulation and fixing conventions remain frozen.
    Neither default/settlement dates nor the credit model are differentiated.
    """
    if not isinstance(gap, GapCashflowPaths) or not isinstance(numeraires, NumerairePaths):
        raise TypeError("typed native gap and exact-date numeraire paths are required")
    if numeraires.dates != margin.dates:
        raise ValueError("numeraire dates must match the exact raw mark grid")
    native = collateralized_closeout_paths(
        margin.dates, values, margin, closeout, terms, gap_cashflows=gap,
        identity=gap.identity, netting_set=gap.netting_set, initial_vm=initial_vm,
        remuneration_fixings=remuneration_fixings,
    )
    deflated = deflate_closeout_paths(native, numeraires, cp_pd, own_pd)
    credit = integrate_closeout_credit(deflated, counterparty_recovery=cp_recovery,
                                      own_recovery=own_recovery)
    tape = build_frozen_mpor_tape(margin.dates, values, margin, closeout, terms,
                                  initial_vm=initial_vm, remuneration_fixings=remuneration_fixings)
    plan = FrozenMporXva(tape, gap, numeraires, cp_pd, own_pd, cp_recovery, own_recovery)
    baseline = evaluate_mpor_xva(np.asarray(values, dtype=np.float64), plan,
                                 backend=NumericalBackend.numpy())
    for actual, expected in ((baseline.raw_exposure, native.raw_exposure),
                             (baseline.deflated_exposure, deflated.values)):
        if not np.array_equal(np.sign(actual), np.sign(expected)):
            raise ValueError("AAD MPOR exposure sign differs from the native closeout ledger")
    for actual, expected in ((baseline.raw_exposure, native.raw_exposure),
                             (baseline.frozen_collateral, native.frozen_collateral),
                             (baseline.deflated_exposure, deflated.values),
                             (baseline.cva_by_default, credit.cva_by_default),
                             (baseline.dva_by_default, credit.dva_by_default)):
        if not np.allclose(actual, expected, atol=1e-8, rtol=1e-12):
            raise ValueError("AAD MPOR objective does not reproduce native closeout credit ledger")
    return plan


def evaluate_mpor_xva(values, plan: FrozenMporXva, *, backend: NumericalBackend,
                      numeraire_values=None, gap_values=None) -> MporXvaGraph:
    """Replay fixed CSA choices; deflate once at tau and integrate dPD(t).

    Optional graph-bearing inputs use [date,path] numeraires and
    [default,path] accumulated gap amounts. They must preserve the typed
    reference's dates, path order, currency and accumulation semantics.
    This is a frozen-branch derivative; a caller evaluating shifted marks
    must independently check that the native CSA choices remain stable.
    """
    if not isinstance(plan, FrozenMporXva):
        raise TypeError("typed frozen MPOR XVA plan required")
    gap = backend.array(plan.gap.amounts) if gap_values is None else backend.array(gap_values)
    nums = (backend.array(np.asarray(plan.numeraires.values, dtype=np.float64).T.copy())
            if numeraire_values is None else backend.array(numeraire_values))
    if nums.shape != (len(plan.tape.dates), plan.tape.path_count):
        raise ValueError("MPOR numeraire values need [date,path] on frozen axes")
    backend.validate_positive(nums)
    result = replay_frozen_mpor(backend.array(values), plan.tape, gap_cashflows=gap, backend=backend)
    deflated = result.raw_exposure / backend.gather(nums, plan.tape.closeout_indices)
    backend.validate(deflated)
    cva, dva = [], []
    zero = backend.array(0.0)
    for event in range(len(plan.tape.default_indices)):
        row = deflated[event]
        cp_weight = plan.cp_pd.increments[event] * (1.0 - plan.cp_recovery)
        own_weight = plan.own_pd.increments[event] * (1.0 - plan.own_recovery)
        if (cp_weight or own_weight) and bool((row == 0.0).any()):
            raise ValueError("credit-bearing MPOR zero exposure is a non-smooth sign kink")
        cva.append(backend.array(backend.sum(backend.where(row > 0, row, zero)) * cp_weight / plan.tape.path_count))
        dva.append(backend.array(backend.sum(backend.where(row < 0, -row, zero)) * own_weight / plan.tape.path_count))
    cva, dva = backend.stack(cva), backend.stack(dva)
    return MporXvaGraph(result.raw_exposure, result.frozen_collateral, deflated,
                        cva, dva, backend.sum(cva), backend.sum(dva))
