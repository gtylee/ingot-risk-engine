"""Source-clock EUR LGM diagnostic for the original MinimalSetup swap.

This is a single-currency LGM-measure comparison, not the original joint
EUR/GBP/FX Sobol simulation. The model clock and proRata calibration are the
pinned ORE choices; path draws are explicitly INGOT PCG64 draws.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import QuantLib as ql

from ingot.calibration.minimal_setup.ore_prorata import (
    MinimalEurOreConventionFit, fit_minimal_eur_ore_convention)
from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
from ingot.curve_views import curve_fingerprint
from ingot.exposure import (CreditInputs, NettingAssignments, TradeMarkCube,
                            aggregate_exposures, deflate_marks,
                            numeraire_paths_from_scenario)
from ingot.exposure.kernels import XvaResult, compute_cva_dva
from ingot.adapters.model_inputs.minimal_setup_eur import (
    MinimalSetupActualCurveBasket,
    build_minimal_setup_actual_eur_basket,
)
from ingot.adapters.market_inputs.minimal_setup_credit import build_minimal_setup_credit_funding_closure
from ingot.adapters.product_inputs.minimal_setup_portfolio import (MinimalSetupPortfolioDiagnostic,
    value_original_minimal_setup_portfolio)
from ingot.simulation.grid import SimulationConfig, SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams
from ingot.simulation.paths import ScenarioPaths
from ingot.simulation.simulator import simulate
from .minimal_setup_xva import _observations


@dataclass(frozen=True, slots=True)
class NativeCoordinateEurSwapDiagnostic:
    contract: MinimalSetupPortfolioDiagnostic
    actual: MinimalSetupActualCurveBasket
    fit: MinimalEurOreConventionFit
    observation_dates: tuple[date, ...]
    paths: ScenarioPaths
    marks_eur: np.ndarray  # [date,path], ex-dividend
    paid_eur: np.ndarray   # [date,path]
    xva: XvaResult
    credit_provenance: str
    scope: str = "single-EUR LGM ACT/360 proRata calibration; INGOT PCG64, no native RNG parity"

    def __post_init__(self):
        shape = (len(self.paths.grid.calendar_dates), len(self.paths.path_ids))
        for name in ("marks_eur", "paid_eur"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite [date,path]")
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    def deflated_gain(self) -> np.ndarray:
        n = self.paths.numeraires["EUR"]
        return self.marks_eur / n + np.cumsum(self.paid_eur / n, axis=0)


def _source_clock_values(contract: MinimalSetupPortfolioDiagnostic,
                         actual: MinimalSetupActualCurveBasket,
                         paths: ScenarioPaths, params: LGMParams) -> tuple[np.ndarray, np.ndarray]:
    dates = paths.grid.calendar_dates
    if (paths.identity.measure != "LGM" or paths.identity.base_currency != "EUR"
            or paths.grid.model_clock != "ACT/360" or dates[0] != contract.asof
            or paths.model_fingerprints["EUR"] != parameter_fingerprint(params)
            or paths.curve_fingerprints["EUR"] != curve_fingerprint(
                actual.discount.source, dates, paths.grid.model_times)):
        raise ValueError("source EUR LGM paths, model or dated curve differ")
    index = {d: i for i, d in enumerate(dates)}
    if len(contract.rows) != 60 or any(r.payment_date not in index or
            (r.fixing_date is not None and r.fixing_date not in index)
            for r in contract.rows):
        raise ValueError("source coupon event dates missing")
    model, curve, projection = LGM1F(params), actual.discount.source, actual.projection.source
    ndate, npath = paths.rate_states["EUR"].shape
    marks, paid = np.zeros((ndate,npath)), np.zeros((ndate,npath))
    for row in contract.rows:
        if row.payment_date <= contract.asof:
            continue
        pay_i = index[row.payment_date]
        pay_t = paths.grid.model_times[pay_i]
        locked = None
        for i in range(pay_i+1):
            day, t, x = dates[i], paths.grid.model_times[i], paths.rate_states["EUR"][i]
            if row.fixing_date is None:
                amount = np.full(npath, row.signed_amount)
            else:
                if (row.leg_no != 1 or row.index_fixing is None or
                        row.fixing_value_date is None or row.fixing_end_date is None):
                    raise ValueError("incomplete source floating coupon")
                value_t = curve.time_from_date(row.fixing_value_date)
                end_t = curve.time_from_date(row.fixing_end_date)
                fix_t = curve.time_from_date(row.fixing_date)
                if locked is None:
                    if not t <= fix_t <= value_t < end_t:
                        raise ValueError("source fixing/value/end order changed")
                    tau = (row.fixing_end_date-row.fixing_value_date).days/360.
                    basis = (projection.discount_date(row.fixing_value_date)
                             /projection.discount_date(row.fixing_end_date)
                             / (curve.discount_date(row.fixing_value_date)
                                /curve.discount_date(row.fixing_end_date)))
                    ratio = (model.conditional_bond(t,value_t,x,curve)
                             /model.conditional_bond(t,end_t,x,curve))
                    adjustment = (1. if day == row.fixing_date else np.exp(
                        (model.H(end_t)-model.H(value_t))
                        *(model.H(end_t)-model.H(pay_t))*(model.zeta(fix_t)-model.zeta(t))))
                    rate = (basis*ratio*adjustment-1.)/tau
                    if day == row.fixing_date:
                        locked = np.array(rate,copy=True)
                else:
                    rate = locked
                amount = -10_000_000.*row.accrual*rate
            if i == pay_i:
                paid[i] += amount
            else:
                marks[i] += amount*model.conditional_bond(t,pay_t,x,curve)
    return marks, paid


def run_minimal_setup_native_coordinate_eur(
    native_input: Path, pythonore_input: Path, *, path_count: int, seed: int,
    run_id: str, alpha_override: tuple[float, ...] | None = None,
) -> NativeCoordinateEurSwapDiagnostic:
    """Price one original EUR swap on source-clock LGM paths and source credit.

    ``alpha_override`` is for zero-vol identity tests; it keeps the fitted
    source target and clearly does not represent source calibrated volatility.
    """
    if path_count < 2 or seed < 0 or not run_id:
        raise ValueError("explicit paths, seed and run ID required")
    native_input, pythonore_input = Path(native_input), Path(pythonore_input)
    contract = value_original_minimal_setup_portfolio(native_input,pythonore_input)
    actual = build_minimal_setup_actual_eur_basket(native_input, through_date=date(2060,12,31))
    model_configuration = resolve_minimal_setup_lgm_calibration(
        native_input,"EUR",actual.discount.source.day_counter)
    fit = fit_minimal_eur_ore_convention(actual,model_configuration,max_alpha=.2)
    alpha = fit.alpha_values if alpha_override is None else tuple(alpha_override)
    if len(alpha) != len(fit.alpha_values):
        raise ValueError("alpha override must retain the source knot schedule")
    params = LGMParams(fit.alpha_times,alpha,(),(fit.kappa,),
        model_reference_date=contract.asof,model_day_counter="ACT/360",
        provenance=f"minimal-setup-ore-prorata:{fit.source_simulation_sha256}:{fit.source_curve_digest}")
    observations = _observations(native_input,contract.asof)
    dates = {contract.asof,*observations}
    for row in contract.rows:
        dates.add(row.payment_date)
        if row.fixing_date is not None: dates.add(row.fixing_date)
        dates.update(d for d in (row.accrual_start,row.accrual_end) if d >= contract.asof)
    dates = tuple(sorted(dates))
    grid = SimulationGrid(dates,tuple((d-contract.asof).days/360. for d in dates),"ACT/360")
    curve = actual.discount.source
    paths = simulate(MultiCcyLgmParams({"EUR":params},{},((1.,),)),
        {"EUR":curve},{},grid,SimulationConfig(path_count,seed,"EUR","EUR","LGM",run_id=run_id))
    marks, paid = _source_clock_values(contract,actual,paths,params)
    if abs(marks[0,0]-contract.npv) > 1e-8 or not np.allclose(marks[-1],0,atol=1e-10):
        raise ArithmeticError("source t0 or maturity swap mark differs")
    credit_market = build_minimal_setup_credit_funding_closure(pythonore_input)
    qdates = tuple(ql.Date(d.day,d.month,d.year) for d in dates)
    credit = CreditInputs(dates,
        tuple(float(credit_market.cpty_a.survivalProbability(qd,True)) for qd in qdates),
        tuple(float(credit_market.bank.survivalProbability(qd,True)) for qd in qdates),
        credit_market.cpty_recovery,credit_market.bank_recovery,"ACT/360",
        "pinned MinimalSetup CPTY_A/BANK source curves; endpoint default approximation")
    cube = TradeMarkCube((contract.trade_id,),dates,
        ((tuple(tuple(float(v) for v in marks[:,p]) for p in range(path_count))),),
        "EUR","ACT/360",paths.path_ids,paths.identity)
    nums = numeraire_paths_from_scenario(paths,"EUR")
    profiles = aggregate_exposures(deflate_marks(cube,nums),
        NettingAssignments((contract.trade_id,),("CPTY_A",)))["CPTY_A"]
    return NativeCoordinateEurSwapDiagnostic(contract,actual,fit,observations,paths,
        marks,paid,compute_cva_dva(profiles,credit),credit.provenance)
