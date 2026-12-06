"""One source-bound MinimalSetup market and model-input diagnostic runner.

This does not claim native ORE path simulation, calibration, or XVA parity.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.errors import UnsupportedInputError
from ingot.market.minimal_setup import (MinimalSetupActualCurveBasket,
                                        build_minimal_setup_actual_eur_basket)
from ingot.market.minimal_setup_gbp_fx import (MinimalSetupGbpFxClosure,
                                               build_minimal_setup_gbp_fx_closure)
from ingot.adapters.market_inputs.minimal_setup_credit import (MinimalSetupCreditFundingClosure,
                                               build_minimal_setup_credit_funding_closure)
from ingot.market.minimal_setup_fx_vol import MinimalFxVolClosure
from ingot.adapters.market_inputs.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol
from ingot.adapters.model_inputs.minimal_setup_gbp import (MinimalGbpSwaptionBasket,
                                                 build_minimal_gbp_swaption_basket)
from ingot.adapters.product_inputs.minimal_setup_portfolio import (MinimalSetupPortfolioDiagnostic,
                                                    _selected_source_files,
                                                    value_original_minimal_setup_portfolio)

_SIMULATION_SHA='da10df8fa5f86244f66a327039f04db61d67e9bea7a9281869a9e48cff13e03c'
_INITIAL_IR=(.01,)*8
_INITIAL_FX=(.1,)*8
_GRID=(1.,2.,3.,4.,5.,7.,10.)
_CORRELATIONS=(('IR:EUR','IR:GBP',.3),('IR:EUR','FX:GBPEUR',0.),('IR:GBP','FX:GBPEUR',0.))


@dataclass(frozen=True,slots=True)
class MinimalSetupModelInputs:
    domestic_currency: str
    currencies: tuple[str,...]
    discretization: str
    scenario_grid: str
    scenario_calendar: str
    sequence: str
    scenario_type: str
    seed: int
    samples: int
    ir_alpha_grid: tuple[float,...]
    ir_initial_alpha: tuple[float,...]
    ir_reversion: float
    fx_sigma_grid: tuple[float,...]
    fx_initial_sigma: tuple[float,...]
    correlations: tuple[tuple[str,str,float],...]
    source_sha256: str
    scope: str = 'pinned_ORE_inputs_not_calibrated_native_model'


@dataclass(frozen=True,slots=True)
class MinimalSetupMarketModelDiagnostic:
    asof: date
    eur: MinimalSetupActualCurveBasket
    gbp: MinimalSetupGbpFxClosure
    gbp_swaption: MinimalGbpSwaptionBasket
    fx: MinimalFxVolClosure
    credit: MinimalSetupCreditFundingClosure
    portfolio_t0: MinimalSetupPortfolioDiagnostic
    model_inputs: MinimalSetupModelInputs
    source_market_sha256: str
    source_entrypoints: tuple[tuple[str,str],...]
    scope: str = 'source_market_and_t0_candidate_no_pathwise_XVA'


def _exact(node: ET.Element,path: str,expected: str,label: str) -> None:
    found=node.findall(path)
    if len(found)!=1 or (found[0].text or '').strip()!=expected:
        raise UnsupportedInputError(f'MinimalSetup {label} differs from pinned simulation')


def _floats(node: ET.Element,path: str) -> tuple[float,...]:
    found=node.findall(path)
    if len(found)!=1 or found[0].text is None:
        raise UnsupportedInputError(f'MinimalSetup missing {path}')
    try:
        values=tuple(float(x.strip()) for x in found[0].text.split(','))
    except ValueError as exc:
        raise UnsupportedInputError(f'MinimalSetup invalid {path}') from exc
    if not values or not all(isfinite(x) for x in values):
        raise UnsupportedInputError(f'MinimalSetup invalid {path}')
    return values


def _model_inputs(source: Path) -> MinimalSetupModelInputs:
    path=source/'simulation.xml'
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError('regular pinned simulation.xml required')
    raw=path.read_bytes(); digest=sha256(raw).hexdigest()
    if digest!=_SIMULATION_SHA:
        raise UnsupportedInputError('simulation.xml differs from pinned MinimalSetup')
    root=ET.fromstring(raw)
    for path,value in (('./Parameters/Discretization','Exact'),('./Parameters/Grid','81,6M'),
                       ('./Parameters/Calendar','EUR,GBP'),('./Parameters/Sequence','SobolBrownianBridge'),
                       ('./Parameters/Scenario','Simple'),('./Parameters/Seed','42'),
                       ('./Parameters/Samples','1000'),('./CrossAssetModel/DomesticCcy','EUR')):
        _exact(root,path,value,path)
    currencies=tuple((x.text or '').strip() for x in root.findall('./CrossAssetModel/Currencies/Currency'))
    if currencies!=('EUR','GBP'):
        raise UnsupportedInputError('simulation currency set changed')
    for name in ('EUR','default'):
        matches=root.findall(f"./CrossAssetModel/InterestRateModels/LGM[@ccy='{name}']")
        if len(matches)!=1:
            raise UnsupportedInputError(f'{name} interest-rate model missing or duplicated')
        node=matches[0]
        for path,value in (('./CalibrationType','Bootstrap'),('./Volatility/Calibrate','Y'),
                           ('./Volatility/VolatilityType','Hagan'),('./Volatility/ParamType','Piecewise'),
                           ('./Reversion/Calibrate','N'),('./Reversion/ReversionType','HullWhite'),
                           ('./Reversion/ParamType','Constant'),('./Reversion/InitialValue','0.03'),
                           ('./ParameterTransformation/ShiftHorizon','0.0'),
                           ('./ParameterTransformation/Scaling','1.0')):
            _exact(node,path,value,f'{name} {path}')
        if _floats(node,'./Volatility/TimeGrid')!=_GRID or _floats(node,'./Volatility/InitialValue')!=_INITIAL_IR:
            raise UnsupportedInputError(f'{name} alpha grid or initial values changed')
        if (node.findtext('./Reversion/TimeGrid') or '').strip():
            raise UnsupportedInputError(f'{name} reversion grid must be empty')
    for name in ('GBP','default'):
        matches=root.findall(f"./CrossAssetModel/ForeignExchangeModels/CrossCcyLGM[@foreignCcy='{name}']")
        if len(matches)!=1:
            raise UnsupportedInputError(f'{name} FX model missing or duplicated')
        node=matches[0]
        for path,value in (('./DomesticCcy','EUR'),('./CalibrationType','Bootstrap'),
                           ('./Sigma/Calibrate','Y'),('./Sigma/ParamType','Piecewise')):
            _exact(node,path,value,f'{name} FX {path}')
        if _floats(node,'./Sigma/TimeGrid')!=_GRID or _floats(node,'./Sigma/InitialValue')!=_INITIAL_FX:
            raise UnsupportedInputError(f'{name} FX sigma grid or initial values changed')
        expiries=tuple(x.strip() for x in (node.findtext('./CalibrationOptions/Expiries') or '').split(','))
        if expiries!=('1Y','2Y','3Y','4Y','5Y','10Y') or (node.findtext('./CalibrationOptions/Strikes') or '').strip():
            raise UnsupportedInputError(f'{name} FX calibration targets changed')
    raw_correlations=root.findall('./CrossAssetModel/InstantaneousCorrelations/Correlation')
    correlations=tuple((x.get('factor1'),x.get('factor2'),float((x.text or '').strip())) for x in raw_correlations)
    if correlations!=_CORRELATIONS:
        raise UnsupportedInputError('cross-asset correlations changed')
    # For [[1,.3,0],[.3,1,0],[0,0,1]], the principal eigenvalues are .7,1,1.3.
    if not (1-correlations[0][2]**2>0):
        raise UnsupportedInputError('cross-asset correlation is not positive definite')
    return MinimalSetupModelInputs('EUR',currencies,'Exact','81,6M','EUR,GBP',
        'SobolBrownianBridge','Simple',42,1000,_GRID,_INITIAL_IR,.03,_GRID,
        _INITIAL_FX,correlations,digest)


def run_minimal_setup_market_model_diagnostic(native_input: Path,
                                              pinned_input: Path) -> MinimalSetupMarketModelDiagnostic:
    """Execute the pinned market builders and original t0 swap candidate together."""
    native,pinned=Path(native_input),Path(pinned_input)
    model=_model_inputs(native)
    native_portfolio,native_engine=_selected_source_files(native)
    pinned_portfolio,pinned_engine=_selected_source_files(pinned)
    entrypoints=tuple((label,sha256(path.read_bytes()).hexdigest()) for label,path in (
        ('native:ore.xml',native/'ore.xml'),('pinned:ore.xml',pinned/'ore.xml'),
        ('native:portfolio_swap.xml',native_portfolio),('pinned:portfolio_swap.xml',pinned_portfolio),
        ('native:pricingengine.xml',native_engine),('pinned:pricingengine.xml',pinned_engine)))
    eur=build_minimal_setup_actual_eur_basket(native,through_date=date(2040,2,5))
    gbp=build_minimal_setup_gbp_fx_closure(pinned)
    gbp_swaption=build_minimal_gbp_swaption_basket(pinned)
    fx=build_minimal_setup_eurgbp_fx_vol(native,pinned)
    credit=build_minimal_setup_credit_funding_closure(pinned)
    portfolio=value_original_minimal_setup_portfolio(native,pinned)
    if (eur.closure.snapshot.asof!=gbp.asof or gbp.asof!=fx.asof or fx.asof!=credit.asof
            or credit.asof!=portfolio.asof or model.source_sha256!=dict(fx.source_hashes).get('simulation.xml')):
        raise UnsupportedInputError('MinimalSetup market/model asof or simulation source mismatch')
    eur_hashes=dict(eur.closure.source_hashes)
    gbp_hashes=dict(gbp.source_hashes)
    credit_hashes=dict(credit.source_hashes)
    portfolio_eur=dict(portfolio.eur_source_hashes)
    portfolio_gbp=dict(portfolio.gbp_fx_source_hashes)
    shared=('todaysmarket.xml','curveconfig.xml','conventions.xml','market_20160205_flat.txt')
    if (any(len({eur_hashes[k],gbp_hashes[k],credit_hashes[k],portfolio_eur[k],portfolio_gbp[k]})!=1 for k in shared)
            or gbp_hashes!=credit_hashes or portfolio.portfolio_sha256!=
            dict(entrypoints)['native:portfolio_swap.xml']
            or portfolio.portfolio_sha256!=dict(entrypoints)['pinned:portfolio_swap.xml']
            or portfolio.pricing_engine_sha256!=dict(entrypoints)['native:pricingengine.xml']
            or portfolio.pricing_engine_sha256!=dict(entrypoints)['pinned:pricingengine.xml']
            or eur_hashes['ore.xml']!=dict(entrypoints)['native:ore.xml']
            or gbp_hashes['ore.xml']!=dict(entrypoints)['pinned:ore.xml']):
        raise UnsupportedInputError('MinimalSetup market components have different source files')
    roles=dict(gbp.named_roles); credit_roles=dict(credit.named_roles)
    if (roles.get('discount:GBP')!='Yield/GBP/GBP1D'
            or roles.get('forward:GBP-LIBOR-3M')!='Yield/GBP/GBP6M'
            or credit_roles.get('credit:CPTY_B')!=credit_roles.get('credit:CPTY_A')
            or credit_roles.get('funding:BANK_EUR_LEND')!=credit_roles.get('funding:BANK_EUR_BORROW')
            or credit.cpty_b is not credit.cpty_a or credit.funding_lend is not credit.funding_borrow
            or eur.basket.observation.discount_curve_id!='Yield/EUR/EUR1D'
            or eur.basket.observation.projection_curve_id!='Yield/EUR/EUR6M'
            or gbp_swaption.discount_role!='Yield/GBP/GBP1D'
            or gbp_swaption.projection_role!='Yield/GBP/GBP6M'):
        raise UnsupportedInputError('MinimalSetup role identities differ')
    if (len(eur.basket.instruments)!=11 or len(gbp_swaption.targets)!=11 or len(fx.targets)!=6
            or fx.source_quote_vol!=.129775 or fx.calibration_pair!='GBPEUR'
            or portfolio.trade_id!='Swap_20y' or portfolio.currency!='EUR'
            or portfolio.coupon_projection!='at_par'
            or abs(fsum(x.present_value for x in portfolio.rows)-portfolio.npv)>1e-8):
        raise UnsupportedInputError('MinimalSetup target or portfolio diagnostic is incomplete')
    identity=sha256(repr((tuple((k,eur_hashes[k]) for k in shared),
        model.source_sha256,entrypoints,credit.named_roles,
        gbp.named_roles)).encode()).hexdigest()
    return MinimalSetupMarketModelDiagnostic(eur.closure.snapshot.asof,eur,gbp,
        gbp_swaption,fx,credit,portfolio,model,identity,entrypoints)


__all__=['MinimalSetupModelInputs','MinimalSetupMarketModelDiagnostic',
         'run_minimal_setup_market_model_diagnostic']
