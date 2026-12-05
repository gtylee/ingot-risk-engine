"""Scenario-consistent INGOT LGM fit to source-built MinimalSetup EUR targets."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.calibration.lgm import calibrate_lgm, price_swaption_diagnostics
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.lgm.types import CalibrationResult, LGMCalibrationSpec
from ingot.market.minimal_setup import MinimalSetupActualCurveBasket
from ingot.simulation.lgm import LGMParams


@dataclass(frozen=True, slots=True)
class MinimalSetupIngotFit:
    """INGOT fit and independent repricing, with ORE engine parity excluded."""
    result: CalibrationResult
    source_simulation_sha256: str
    source_alpha_grid: tuple[float, ...]
    effective_alpha_grid: tuple[float, ...]
    initial_alpha: float
    repricing_residuals: tuple[float, ...]
    ore_float_spread_mapping: str = "proRata"

    def require_ore_engine_parity(self) -> None:
        raise ValueError("ORE AnalyticLgmSwaptionEngine uses proRata floating-spread mapping; "
                         "INGOT uses exact conditional at-par coupons; ORE calibration clock is ACT/360 "
                         "while this INGOT fit uses ACT/365F")


def fit_minimal_setup_ingot_lgm(actual: MinimalSetupActualCurveBasket,
                                source_input: str | Path, *, alpha_upper_bound: float,
                                quadrature_order: int = 32, bracket_steps: int = 32) -> MinimalSetupIngotFit:
    """Fit the 11 QL targets under INGOT's conditional-coupon convention.

    The alpha bound is an explicit solver bound, not an ORE configuration
    value. This entry point never labels its result as an ORE engine fit.
    """
    if not isinstance(actual,MinimalSetupActualCurveBasket):
        raise TypeError("source-built MinimalSetup actual EUR curve basket required")
    if not isfinite(alpha_upper_bound) or alpha_upper_bound<=0:
        raise ValueError("finite positive alpha solver bound required")
    source=Path(source_input)/"simulation.xml"
    if source.is_symlink() or not source.is_file():
        raise ValueError("regular source simulation XML required")
    contents=source.read_bytes()
    digest=sha256(contents).hexdigest()
    if dict(actual.basket.observation.source_hashes).get("simulation.xml")!=digest:
        raise ValueError("simulation XML differs from resolved actual basket")
    root=ET.fromstring(contents)
    lgm=root.find("./CrossAssetModel/InterestRateModels/LGM[@ccy='EUR']")
    if lgm is None: raise ValueError("EUR LGM model configuration missing")
    def required(path,expected):
        value=lgm.findtext(path)
        if value is None or value.strip()!=expected:
            raise ValueError(f"unsupported MinimalSetup EUR LGM {path}: expected {expected}")
    for path,value in (("./CalibrationType","Bootstrap"),("./Volatility/Calibrate","Y"),
                       ("./Volatility/VolatilityType","Hagan"),
                       ("./Volatility/ParamType","Piecewise"),
                       ("./Reversion/Calibrate","N"),
                       ("./Reversion/ReversionType","HullWhite"),
                       ("./Reversion/ParamType","Constant"),
                       ("./Reversion/InitialValue","0.03"),
                       ("./ParameterTransformation/ShiftHorizon","0.0"),
                       ("./ParameterTransformation/Scaling","1.0")):
        required(path,value)
    if lgm.find("./Reversion/TimeGrid") is None or (lgm.findtext("./Reversion/TimeGrid") or "").strip():
        raise ValueError("constant HullWhite reversion requires an empty TimeGrid")
    if (lgm.findtext("./FloatSpreadMapping") or "proRata").strip()!="proRata":
        raise ValueError("unsupported ORE floating-spread mapping")
    grid=tuple(float(x.strip()) for x in lgm.findtext("./Volatility/TimeGrid","").split(",") if x.strip())
    initial=tuple(float(x.strip()) for x in lgm.findtext("./Volatility/InitialValue","").split(",") if x.strip())
    if grid!=(1.,2.,3.,4.,5.,7.,10.) or initial!=(.01,)*8:
        raise ValueError("MinimalSetup source volatility grid or initial alpha differs")
    instruments=actual.basket.instruments
    if (len(instruments)!=11 or any(i.convention.coupon_projection!="at_par"
                                or i.convention.model_day_count!="ACT/365F"
                                or i.projection_curve_digest!=source_curve_digest(actual.projection)
                                or i.source_curve_digest!=source_curve_digest(actual.discount)
                                for i in instruments)):
        raise ValueError("actual basket model clock, coupon convention, or source curves differ")
    spec=LGMCalibrationSpec(actual.closure.snapshot.asof,.03,"ACT/365F",
                            source_curve_digest(actual.discount),max_alpha=alpha_upper_bound,
                            quadrature_order=quadrature_order,bracket_steps=bracket_steps,
                            projection_curve_digest=source_curve_digest(actual.projection))
    result=calibrate_lgm(instruments,spec,actual.discount,projection_curve=actual.projection)
    if not result.success: raise ArithmeticError(f"INGOT MinimalSetup basket fit failed: {result.status}")
    params=LGMParams(result.alpha_times,result.alpha_values,(),(result.kappa,),
                     model_reference_date=result.model_reference_date,
                     model_day_counter=result.model_day_counter,provenance="manual-minimalsetup-reprice")
    residuals=tuple(price_swaption_diagnostics(i,result.model_reference_date,actual.discount,
                                                params,quadrature_order=quadrature_order,
                                                projection_curve=actual.projection).price-i.target_price
                    for i in instruments)
    if max(abs(r) for r in residuals)>1e-8:
        raise ArithmeticError("independent INGOT basket reprice exceeds 1e-8 unit price")
    return MinimalSetupIngotFit(result,digest,grid,
                                tuple(i.expiry_time for i in instruments[:-1]),initial[0],residuals)


MinimalSetupIngotFit.__module__ = "ingot.calibration.minimal_setup_fit"
fit_minimal_setup_ingot_lgm.__module__ = "ingot.calibration.minimal_setup_fit"
