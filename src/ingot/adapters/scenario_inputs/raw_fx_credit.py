"""Identity-bound ordinary exposure and credit for one stochastic FX forward."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ingot.exposure import (DeflatedExposureProfiles, DiscountedMarkCube,
                            NettingAssignments, NumerairePaths, TradeMarkCube,
                            XvaResult, aggregate_exposures, compute_cva_dva,
                            deflate_marks, numeraire_paths_from_date_path)
from ingot.exposure.lifecycle_credit import BoundNettingCredit
from ingot.adapters.scenario_inputs.raw_stochastic_fx import RawStochasticGbpUsdForwardRun


@dataclass(frozen=True, slots=True)
class RawStochasticFxCreditRun:
    scenario: RawStochasticGbpUsdForwardRun
    bound_credit: BoundNettingCredit
    credit_source_kind: str
    raw_marks: TradeMarkCube
    numeraires: NumerairePaths
    deflated_marks: DiscountedMarkCube
    exposure: DeflatedExposureProfiles
    adjustment: XvaResult
    discounted_cumulative_gain: np.ndarray

    def __post_init__(self):
        gain = np.array(self.discounted_cumulative_gain, dtype=float, copy=True)
        if (gain.shape != self.scenario.values.marks.shape or not np.isfinite(gain).all()):
            raise ValueError("discounted gain must match scenario [date,path] axes")
        gain.setflags(write=False)
        object.__setattr__(self, "discounted_cumulative_gain", gain)


def bind_stochastic_fx_exposure_credit(
    scenario: RawStochasticGbpUsdForwardRun, bound_credit: BoundNettingCredit,
    *, credit_source_kind: str,
) -> RawStochasticFxCreditRun:
    """Deflate raw marks at the USD bank account once and integrate credit.

    This is endpoint ordinary CVA/DVA. Settlement payments enter the separate
    signed discounted gain, not a closeout or MPOR exposure calculation.
    """
    if not isinstance(scenario, RawStochasticGbpUsdForwardRun):
        raise TypeError("typed raw stochastic FX scenario is required")
    if not isinstance(bound_credit, BoundNettingCredit):
        raise TypeError("typed netting credit binding is required")
    identity = scenario.paths.identity
    dates = scenario.values.dates
    if (bound_credit.identity != identity or bound_credit.netting_set != scenario.trade.netting_set
            or bound_credit.currency != "USD" or scenario.values.identity != identity
            or bound_credit.counterparty_obligor != scenario.trade.counterparty):
        raise ValueError("credit obligor, netting set, currency and scenario identity must match raw FX")
    if (bound_credit.credit.dates != dates
            or bound_credit.credit.clock_id != identity.day_counter):
        raise ValueError("credit survival dates and clock must match scenario exposure grid")
    if credit_source_kind not in ("synthetic_nodes", "raw_typed"):
        raise ValueError("credit source kind must be synthetic_nodes or raw_typed")
    expected_sources = (("synthetic_nodes:",) if credit_source_kind == "synthetic_nodes"
                        else ("raw_typed:", "SpreadCDS:USD:"))
    if not bound_credit.credit.provenance.startswith(expected_sources):
        raise ValueError("credit provenance must explicitly identify its source kind")
    values = scenario.values
    marks = TradeMarkCube((scenario.trade.trade_id,), dates,
                          (tuple(tuple(float(x) for x in path) for path in values.marks.T),),
                          "USD", identity.day_counter, identity.path_ids, identity)
    bank_account = np.exp(scenario.paths.log_domestic_account)
    numeraires = numeraire_paths_from_date_path(dates, bank_account,
                                                 clock_id=identity.day_counter,
                                                 identity=identity)
    discounted = deflate_marks(marks, numeraires)
    discounted_values = np.asarray(discounted.values[0]).T
    if not np.allclose(discounted_values, values.deflated_marks, rtol=1e-12, atol=1e-10):
        raise ValueError("domestic account deflation differs from scenario values")
    if not np.allclose(values.paid_cashflows / bank_account, values.deflated_cashflows,
                       rtol=1e-12, atol=1e-10):
        raise ValueError("signed discounted payments differ from domestic account deflation")
    profile = aggregate_exposures(
        discounted,
        NettingAssignments((scenario.trade.trade_id,), (scenario.trade.netting_set,)),
    )[scenario.trade.netting_set]
    adjustment = compute_cva_dva(profile, bound_credit.credit)
    gain = values.deflated_marks + np.cumsum(values.deflated_cashflows, axis=0)
    return RawStochasticFxCreditRun(scenario, bound_credit, credit_source_kind,
                                     marks, numeraires, discounted, profile,
                                     adjustment, gain)
