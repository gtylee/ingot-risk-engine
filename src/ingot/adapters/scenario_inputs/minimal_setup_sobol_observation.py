"""Bounded source-grid Sobol diagnostic for the MinimalSetup EUR swap.

The 81-step three-factor stream is retained exactly. GBP and FX factors are
consumed to preserve QL ordering, while only the domestic EUR LGM coordinate
is evolved. This is not a full cross-asset scenario-market reproduction.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention
from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
from ingot.curve_views import curve_fingerprint
from ingot.exposure import (CreditInputs, NettingAssignments, TradeMarkCube,
    aggregate_exposures, deflate_marks, numeraire_paths_from_scenario)
from ingot.exposure.kernels import DeflatedExposureProfiles, XvaResult, compute_cva_dva
from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
from ingot.adapters.market_inputs.minimal_setup_credit import build_minimal_setup_credit_funding_closure
from ingot.adapters.product_inputs.minimal_setup_portfolio import value_original_minimal_setup_portfolio
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint
from ingot.simulation.sobol_bridge import SobolBridgeStream
from .minimal_setup_xva import _observations
from .ore_sampled_curve import OreSampledCurve, pinned_sampled_tenors


_FACTORS = ("IR:EUR", "IR:GBP", "FX:GBPEUR")


@dataclass(frozen=True, slots=True)
class MinimalSetupSobolObservationDiagnostic:
    paths: ScenarioPaths
    marks_eur: np.ndarray  # [observation,date path], includes t0
    paid_eur: np.ndarray   # payments bucketed at next observation, diagnostic
    ordinary_t0: float
    exposures: DeflatedExposureProfiles
    xva: XvaResult
    stream_fingerprint: str
    projection_fingerprint: str
    source_simulation_sha256: str
    backfilled_coupon_count: int
    market_view: str = "direct_conditional"
    scope: str = ("source 81-step 3-factor Sobol EUR coordinate; observation-date "
                  "index backfill; no GBP/FX scenario market or native cube parity")

    def __post_init__(self):
        shape = (len(self.paths.grid.calendar_dates),len(self.paths.path_ids))
        for name in ("marks_eur","paid_eur"):
            value = np.array(getattr(self,name),copy=True,dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite [observation,path]")
            value.setflags(write=False)
            object.__setattr__(self,name,value)


def _source_stream(native_input: Path, observations: tuple[date,...],
                   asof: date, path_count: int, source_sha: str) -> SobolBridgeStream:
    data = (native_input/"simulation.xml").read_bytes()
    if (native_input/"simulation.xml").is_symlink() or sha256(data).hexdigest()!=source_sha:
        raise ValueError("source simulation XML differs from calibrated target")
    node=ET.fromstring(data).find("./Parameters")
    if node is None or any((node.findtext(key) or "").strip()!=expected for key,expected in (
        ("Grid","81,6M"),("Calendar","EUR,GBP"),("Sequence","SobolBrownianBridge"),
        ("Seed","42"),("Samples","1000"),("Discretization","Exact"))):
        raise ValueError("source process grid or Sobol settings changed")
    if (node.findtext("Ordering") or "Steps").strip()!="Steps" or (
            node.findtext("DirectionIntegers") or "JoeKuoD7").strip()!="JoeKuoD7":
        raise ValueError("source Brownian bridge ordering changed")
    if path_count not in (50,1000):
        raise ValueError("only historical 50-path or original 1000-path diagnostics are supported")
    times=(0.,)+tuple((d-asof).days/360. for d in observations)
    return SobolBridgeStream(42,times,_FACTORS,tuple(range(path_count)),"domestic_cross_asset")


def _observation_marks(contract, actual, paths: ScenarioPaths, model: LGM1F,
                       *, market_view: str = "direct_conditional",
                       ore_process_compatibility: bool = False):
    dates=paths.grid.calendar_dates
    times=paths.grid.model_times
    if ore_process_compatibility:
        qasof=ql.Date(contract.asof.day,contract.asof.month,contract.asof.year)
        actual_actual=ql.ActualActual(ql.ActualActual.ISDA)
        if (any(abs(t-actual_actual.yearFraction(qasof,
                ql.Date(day.day,day.month,day.year)))>1e-14
                for day,t in zip(dates,times))
                or tuple(paths.source_curve_times)!=tuple(
                    (day-contract.asof).days/360. for day in dates)):
            raise ValueError("ORE process and source curve time maps differ")
    process_clock = paths.grid.model_clock
    allowed_process_clocks = {"ACT/ACT-ISDA", "Actual/Actual (ISDA)"}
    if (paths.identity.measure!="LGM" or paths.identity.base_currency!="EUR"
            or (process_clock not in allowed_process_clocks if ore_process_compatibility
                else process_clock != "ACT/360")
            or dates[0]!=contract.asof
            or (not ore_process_compatibility and any(
                abs(t-(day-contract.asof).days/360.)>1e-14
                for day,t in zip(dates,times)))
            or paths.model_fingerprints["EUR"]!=parameter_fingerprint(model.params)
            or paths.curve_fingerprints["EUR"]!=curve_fingerprint(
                actual.discount.source,dates,
                tuple((day-contract.asof).days/360. for day in dates)
                if ore_process_compatibility else times)):
        raise ValueError("source observation clock, model or discount fingerprint differs")
    states=paths.rate_states["EUR"]
    if market_view not in {"direct_conditional","sampled_tenors"}:
        raise ValueError("unsupported observation market view")
    if ore_process_compatibility and market_view!="sampled_tenors":
        raise ValueError("ORE process compatibility requires sampled-tenor market")
    discount,projection=actual.discount.source,actual.projection.source
    ndate,npath=states.shape
    marks,paid=np.zeros((ndate,npath)),np.zeros((ndate,npath))
    backfilled=0
    sampled=[]
    if market_view=="sampled_tenors":
        sampled=[(OreSampledCurve(day,discount,model,states[i],
                                 model_time=times[i] if ore_process_compatibility else None),
                  OreSampledCurve(day,projection,model,states[i]))
                 for i,day in enumerate(dates)]
    index=ql.Euribor6M(ql.YieldTermStructureHandle(
        actual.closure.market.forwarding_curves["EUR-EURIBOR-6M"]))
    for row in contract.rows:
        if row.payment_date<=contract.asof: continue
        payment_t=discount.time_from_date(row.payment_date)
        locked=None
        for i,(day,t) in enumerate(zip(dates,times)):
            if day>row.payment_date: break
            x=states[i]
            if row.fixing_date is None:
                amount=np.full(npath,row.signed_amount)
            else:
                if locked is None and day>=row.fixing_date:
                    # FixingManager::applyFixings assigns the fixing observed
                    # at this scenario date to earlier required dates.
                    qday=ql.Date(day.day,day.month,day.year)
                    current=index.fixingCalendar().adjust(qday,ql.Following)
                    value=index.valueDate(current).to_date()
                    end=index.maturityDate(index.valueDate(current)).to_date()
                    vt,et=discount.time_from_date(value),discount.time_from_date(end)
                    tau=(end-value).days/360.
                    basis=(projection.discount_date(value)/projection.discount_date(end)
                           /(discount.discount_date(value)/discount.discount_date(end)))
                    if sampled:
                        locked=(sampled[i][1].discount_date(value)
                                /sampled[i][1].discount_date(end)-1.)/tau
                    else:
                        ratio=(model.conditional_bond(t,vt,x,discount)
                               /model.conditional_bond(t,et,x,discount))
                        locked=(basis*ratio-1.)/tau
                    if day>row.fixing_date: backfilled+=1
                if locked is None:
                    vt=discount.time_from_date(row.fixing_value_date)
                    et=discount.time_from_date(row.fixing_end_date)
                    ft=discount.time_from_date(row.fixing_date)
                    tau=(row.fixing_end_date-row.fixing_value_date).days/360.
                    basis=(projection.discount_date(row.fixing_value_date)
                           /projection.discount_date(row.fixing_end_date)
                           /(discount.discount_date(row.fixing_value_date)
                             /discount.discount_date(row.fixing_end_date)))
                    if sampled:
                        rate=(sampled[i][1].discount_date(row.fixing_value_date)
                              /sampled[i][1].discount_date(row.fixing_end_date)-1.)/tau
                    else:
                        ratio=(model.conditional_bond(t,vt,x,discount)
                               /model.conditional_bond(t,et,x,discount))
                        adjust=np.exp((model.H(et)-model.H(vt))
                                      *(model.H(et)-model.H(payment_t))*(model.zeta(ft)-model.zeta(t)))
                        rate=(basis*ratio*adjust-1.)/tau
                else:
                    rate=locked
                amount=-10_000_000.*row.accrual*rate
            if day==row.payment_date:
                paid[i]+=amount
            elif day<row.payment_date:
                marks[i]+=amount*(sampled[i][0].discount_date(row.payment_date)
                                  if sampled else model.conditional_bond(t,payment_t,x,discount))
        # Payment on a non-observation date is bucketed only for the
        # diagnostic paid ledger; observation marks are already ex-dividend.
        if row.payment_date not in dates:
            next_i=next((i for i,d in enumerate(dates) if d>row.payment_date),None)
            if next_i is not None:
                if row.fixing_date is None: amount=np.full(npath,row.signed_amount)
                elif locked is not None: amount=-10_000_000.*row.accrual*locked
                else: raise ValueError("payment occurred before fixing backfill")
                paid[next_i]+=amount
    if sampled:
        marks[0]=contract.npv  # ORE calculates t0 on the ordinary initial market.
    return marks,paid,backfilled


def run_minimal_setup_sobol_observation(native_input: Path, pythonore_input: Path,
                                        *, path_count: int, run_id: str,
                                        market_view: str = "direct_conditional"
                                        ) -> MinimalSetupSobolObservationDiagnostic:
    if not run_id: raise ValueError("explicit run identity required")
    native_input,pythonore_input=Path(native_input),Path(pythonore_input)
    contract=value_original_minimal_setup_portfolio(native_input,pythonore_input)
    actual=build_minimal_setup_actual_eur_basket(native_input,
        through_date=date(2080,12,31) if market_view=="sampled_tenors" else date(2060,12,31))
    model_configuration=resolve_minimal_setup_lgm_calibration(
        native_input,"EUR",actual.discount.source.day_counter)
    fit=fit_minimal_eur_ore_convention(actual,model_configuration,max_alpha=.2)
    observations=_observations(native_input,contract.asof)
    stream=_source_stream(native_input,observations,contract.asof,path_count,fit.source_simulation_sha256)
    if market_view=="sampled_tenors":
        pinned_sampled_tenors((native_input/"simulation.xml").read_bytes())
    dates=(contract.asof,)+observations
    grid=SimulationGrid(dates,stream.model_times,"ACT/360")
    params=LGMParams(fit.alpha_times,fit.alpha_values,(),(fit.kappa,),
        model_reference_date=contract.asof,model_day_counter="ACT/360",
        provenance=f"minimal-setup-ore-prorata:{fit.source_simulation_sha256}:{fit.source_curve_digest}")
    model=LGM1F(params)
    draws=stream.draws()
    states=np.zeros((len(dates),path_count))
    for i,(left,right) in enumerate(zip(grid.model_times,grid.model_times[1:])):
        states[i+1]=states[i]+np.sqrt(model.zeta(right)-model.zeta(left))*draws[i,0]
    curve=actual.discount.source
    numeraires=np.vstack([model.numeraire(t,x,curve) for t,x in zip(grid.model_times,states)])
    identity=ScenarioIdentity(run_id,"EUR","EUR","LGM",contract.asof,"ACT/360",stream.path_ids)
    spec=MultiCcyLgmParams({"EUR":params},{},((1.,),))
    paths=ScenarioPaths(MappingProxyType({"EUR":states}),MappingProxyType({}),
        MappingProxyType({"EUR":numeraires}),grid,stream.path_ids,"EUR","EUR","LGM",
        identity,MappingProxyType({"EUR":parameter_fingerprint(params)}),
        model_spec_fingerprint(spec),MappingProxyType({"EUR":curve_fingerprint(
            curve,dates,grid.model_times)}),_grid_fingerprint(grid))
    marks,paid,backfilled=_observation_marks(contract,actual,paths,model,
                                            market_view=market_view)
    credit_market=build_minimal_setup_credit_funding_closure(pythonore_input)
    qdates=tuple(ql.Date(d.day,d.month,d.year) for d in dates)
    credit=CreditInputs(dates,
        tuple(float(credit_market.cpty_a.survivalProbability(qd,True)) for qd in qdates),
        tuple(float(credit_market.bank.survivalProbability(qd,True)) for qd in qdates),
        credit_market.cpty_recovery,credit_market.bank_recovery,"ACT/360",
        "pinned MinimalSetup CPTY_A/BANK; observation endpoint default approximation")
    cube=TradeMarkCube((contract.trade_id,),dates,
        (tuple(tuple(float(v) for v in marks[:,p]) for p in range(path_count)),),
        "EUR","ACT/360",paths.path_ids,identity)
    profiles=aggregate_exposures(deflate_marks(cube,numeraire_paths_from_scenario(paths,"EUR")),
        NettingAssignments((contract.trade_id,),("CPTY_A",)))["CPTY_A"]
    return MinimalSetupSobolObservationDiagnostic(paths,marks,paid,contract.npv,
        profiles,compute_cva_dva(profiles,credit),sha256(repr((stream.algorithm,stream.seed,
        stream.model_times,stream.factor_order,stream.path_ids)).encode()).hexdigest(),
        curve_fingerprint(actual.projection.source,dates,grid.model_times),
        fit.source_simulation_sha256,backfilled,market_view)
