"""Pinned ORE MinimalSetup process/report coordinate adapter.

This deliberately does not relabel a coherent ACT/360 LGM simulation. ORE's
source process grid defaults to Actual/Actual ISDA, while the source EUR curve
and calibration use ACT/360. The two clocks are explicit and separately bound.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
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
    aggregate_exposures, deflate_marks, numeraire_paths_from_date_path)
from ingot.exposure.kernels import DeflatedExposureProfiles, XvaResult, compute_cva_dva
from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
from ingot.adapters.market_inputs.minimal_setup_credit import build_minimal_setup_credit_funding_closure
from ingot.adapters.product_inputs.minimal_setup_portfolio import value_original_minimal_setup_portfolio
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.sobol_bridge import SobolBridgeStream
from .minimal_setup_sobol_observation import _observation_marks, _source_stream
from .minimal_setup_xva import _observations
from .ore_sampled_curve import pinned_sampled_tenors


@dataclass(frozen=True,slots=True)
class OreCompatibilityPaths:
    """Source-specific split-clock states, not general ScenarioPaths."""
    grid: SimulationGrid
    identity: ScenarioIdentity
    rate_states: object
    numeraires: np.ndarray
    model_fingerprints: object
    curve_fingerprints: object
    source_curve_clock: str
    source_curve_times: tuple[float,...]
    stream_fingerprint: str

    def __post_init__(self):
        shape=(len(self.grid.calendar_dates),len(self.identity.path_ids))
        state=np.array(self.rate_states["EUR"],dtype=float,copy=True)
        nums=np.array(self.numeraires,dtype=float,copy=True)
        asof=self.identity.clock_reference_date
        qasof=ql.Date(asof.day,asof.month,asof.year)
        clock=ql.ActualActual(ql.ActualActual.ISDA)
        if (self.grid.model_clock!="ACT/ACT-ISDA" or self.source_curve_clock!="ACT/360"
                or self.identity.day_counter!=self.grid.model_clock
                or self.identity.measure!="LGM" or self.identity.base_currency!="EUR"
                or self.identity.measure_currency!="EUR"
                or self.identity.clock_reference_date!=self.grid.calendar_dates[0]
                or state.shape!=shape or nums.shape!=shape
                or not np.isfinite(state).all() or not np.isfinite(nums).all()
                or np.any(nums<=0) or not np.all(nums[0]==1)
                or len(self.source_curve_times)!=shape[0]
                or any(not np.isfinite(t) or abs(t-(d-asof).days/360.)>1e-14
                       for d,t in zip(self.grid.calendar_dates,self.source_curve_times))
                or any(abs(t-clock.yearFraction(qasof,ql.Date(d.day,d.month,d.year)))>1e-14
                       for d,t in zip(self.grid.calendar_dates,self.grid.model_times))
                or set(self.model_fingerprints)!={"EUR"}
                or set(self.curve_fingerprints)!={"EUR"}
                or len(self.stream_fingerprint)!=64):
            raise ValueError("split-clock ORE path identity, source view or arrays differ")
        state.setflags(write=False)
        nums.setflags(write=False)
        object.__setattr__(self,"rate_states",MappingProxyType({"EUR":state}))
        object.__setattr__(self,"numeraires",nums)
        object.__setattr__(self,"model_fingerprints",MappingProxyType(dict(self.model_fingerprints)))
        object.__setattr__(self,"curve_fingerprints",MappingProxyType(dict(self.curve_fingerprints)))


@dataclass(frozen=True,slots=True)
class MinimalSetupOreCompatibilityDiagnostic:
    paths: OreCompatibilityPaths
    raw_marks_eur: np.ndarray       # [date,path], contractual ex-dividend
    cube_marks_eur: np.ndarray      # [date,path], ORE NPV*FX/N units
    paid_eur: np.ndarray
    exposures: DeflatedExposureProfiles
    xva: XvaResult
    ordinary_t0: float
    source_simulation_sha256: str
    backfilled_coupon_count: int
    scope: str = "pinned MinimalSetup 81-step ORE split-clock EUR compatibility; GBP/FX not valued"

    def __post_init__(self):
        shape=self.paths.numeraires.shape
        for name in ("raw_marks_eur","cube_marks_eur","paid_eur"):
            value=np.array(getattr(self,name),dtype=float,copy=True)
            if value.shape!=shape or not np.isfinite(value).all():
                raise ValueError(f"{name} requires finite [date,path] values")
            value.setflags(write=False)
            object.__setattr__(self,name,value)
        if not np.allclose(self.cube_marks_eur,
                           self.raw_marks_eur/self.paths.numeraires,rtol=0,atol=1e-10):
            raise ValueError("ORE cube units must be NPV/N for the EUR trade")


def run_minimal_setup_ore_compatibility(native_input: Path, pinned_input: Path,
                                        *, path_count: int, run_id: str
                                        ) -> MinimalSetupOreCompatibilityDiagnostic:
    """Run source XML and source curves without reading any expected output."""
    if not run_id: raise ValueError("explicit compatibility run ID required")
    native_input,pinned_input=Path(native_input),Path(pinned_input)
    contract=value_original_minimal_setup_portfolio(native_input,pinned_input)
    actual=build_minimal_setup_actual_eur_basket(native_input,through_date=date(2080,12,31))
    model_configuration=resolve_minimal_setup_lgm_calibration(
        native_input,"EUR",actual.discount.source.day_counter)
    fit=fit_minimal_eur_ore_convention(actual,model_configuration,max_alpha=.2)
    observations=_observations(native_input,contract.asof)
    source_stream=_source_stream(native_input,observations,contract.asof,path_count,
                                 fit.source_simulation_sha256)
    raw=(native_input/"simulation.xml").read_bytes()
    parameters=ET.fromstring(raw).find("./Parameters")
    if (parameters is None or parameters.find("DayCounter") is not None
            or fit.model_clock!="ACT/360"):
        raise ValueError("pinned ORE default Actual/Actual process and ACT/360 calibration required")
    pinned_sampled_tenors(raw)
    qasof=ql.Date(contract.asof.day,contract.asof.month,contract.asof.year)
    day_count=ql.ActualActual(ql.ActualActual.ISDA)
    dates=(contract.asof,)+observations
    process_times=(0.,)+tuple(day_count.yearFraction(
        qasof,ql.Date(d.day,d.month,d.year)) for d in observations)
    grid=SimulationGrid(dates,process_times,"ACT/ACT-ISDA")
    stream=replace(source_stream,model_times=process_times)
    params=LGMParams(fit.alpha_times,fit.alpha_values,(),(.03,),
        model_reference_date=contract.asof,model_day_counter="ACT/360",
        provenance=f"minimal-ore-compat:{fit.source_simulation_sha256}:{fit.source_curve_digest}")
    model=LGM1F(params)
    draws=stream.draws()
    state=np.zeros((len(dates),path_count))
    for i,(start,end) in enumerate(zip(process_times,process_times[1:])):
        state[i+1]=state[i]+np.sqrt(model.zeta(end)-model.zeta(start))*draws[i,0]
    curve=actual.discount.source
    nums=np.vstack([model.numeraire(t,x,curve) for t,x in zip(process_times,state)])
    identity=ScenarioIdentity(run_id,"EUR","EUR","LGM",contract.asof,
                              "ACT/ACT-ISDA",stream.path_ids)
    source_times=tuple((d-contract.asof).days/360. for d in dates)
    stream_digest=sha256(repr((stream.algorithm,stream.seed,stream.model_times,
                                stream.factor_order,stream.path_ids)).encode()).hexdigest()
    paths=OreCompatibilityPaths(grid,identity,{"EUR":state},nums,
        {"EUR":parameter_fingerprint(params)},
        {"EUR":curve_fingerprint(curve,dates,source_times)},"ACT/360",
        source_times,stream_digest)
    marks,paid,backfilled=_observation_marks(contract,actual,paths,model,
        market_view="sampled_tenors",ore_process_compatibility=True)
    cube_marks=marks/nums
    credit_market=build_minimal_setup_credit_funding_closure(pinned_input)
    qdates=tuple(ql.Date(d.day,d.month,d.year) for d in dates)
    credit=CreditInputs(dates,
        tuple(float(credit_market.cpty_a.survivalProbability(qd,True)) for qd in qdates),
        tuple(float(credit_market.bank.survivalProbability(qd,True)) for qd in qdates),
        credit_market.cpty_recovery,credit_market.bank_recovery,"ACT/ACT-ISDA",
        "pinned MinimalSetup source CPTY_A/BANK survival on ORE observation dates")
    cube=TradeMarkCube((contract.trade_id,),dates,
        (tuple(tuple(float(v) for v in marks[:,p]) for p in range(path_count)),),
        "EUR","ACT/ACT-ISDA",stream.path_ids,identity)
    numeraires=numeraire_paths_from_date_path(dates,nums,
        clock_id="ACT/ACT-ISDA",identity=identity)
    profiles=aggregate_exposures(deflate_marks(cube,numeraires),
        NettingAssignments((contract.trade_id,),("CPTY_A",)))["CPTY_A"]
    return MinimalSetupOreCompatibilityDiagnostic(paths,marks,cube_marks,paid,
        profiles,compute_cva_dva(profiles,credit),contract.npv,
        fit.source_simulation_sha256,backfilled)
