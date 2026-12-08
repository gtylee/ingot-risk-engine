
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from datetime import date
from hashlib import sha256
from math import fsum
from pathlib import Path
from shutil import copy2

import pytest

from ingot.errors import UnsupportedInputError
from ingot.adapters.scenario_inputs.minimal_setup_diagnostic import run_minimal_setup_market_model_diagnostic

NATIVE=NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PINNED=PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


@pytest.fixture(scope='module')
def result():
    return run_minimal_setup_market_model_diagnostic(NATIVE,PINNED)


def test_complete_source_market_and_t0_candidate(result):
    assert result.asof==date(2016,2,5)
    assert len(result.eur.basket.instruments)==11
    assert len(result.gbp_swaption.targets)==11
    assert len(result.fx.targets)==6
    assert result.fx.source_quote_vol==.129775
    assert result.fx.calibration_pair=='GBPEUR'
    assert result.portfolio_t0.trade_id=='Swap_20y'
    assert result.portfolio_t0.currency=='EUR'
    assert result.portfolio_t0.coupon_projection=='at_par'
    assert len(result.portfolio_t0.rows)==60
    assert abs(result.portfolio_t0.npv-1335.21417664428)<1e-8
    assert abs(fsum(row.present_value for row in result.portfolio_t0.rows)-result.portfolio_t0.npv)<1e-8
    assert result.scope=='source_market_and_t0_candidate_no_pathwise_XVA'
    assert len(result.source_market_sha256)==64


def test_model_grid_correlation_and_bound_roles(result):
    model=result.model_inputs
    assert (model.domestic_currency,model.currencies)==('EUR',('EUR','GBP'))
    assert (model.discretization,model.scenario_grid,model.scenario_calendar)==('Exact','81,6M','EUR,GBP')
    assert (model.sequence,model.scenario_type,model.seed,model.samples)==('SobolBrownianBridge','Simple',42,1000)
    assert model.ir_alpha_grid==model.fx_sigma_grid==(1.,2.,3.,4.,5.,7.,10.)
    assert model.ir_initial_alpha==(.01,)*8
    assert model.fx_initial_sigma==(.1,)*8
    assert model.ir_reversion==.03
    assert model.correlations==( ('IR:EUR','IR:GBP',.3),
                                 ('IR:EUR','FX:GBPEUR',0.),
                                 ('IR:GBP','FX:GBPEUR',0.) )
    assert model.source_sha256==sha256((NATIVE/'simulation.xml').read_bytes()).hexdigest()
    assert model.scope=='pinned_ORE_inputs_not_calibrated_native_model'
    assert dict(result.gbp.named_roles)['forward:GBP-LIBOR-3M']=='Yield/GBP/GBP6M'
    assert result.credit.cpty_b is result.credit.cpty_a
    assert result.credit.funding_lend is result.credit.funding_borrow
    assert result.credit.bank_pillar==date(2017,3,20)
    assert abs(result.credit.bank.survivalProbability(__import__('QuantLib').Date(20,3,2017))-
               .9812446949543379)<1e-14


def test_source_common_market_and_portfolio_hashes_match(result):
    common=('todaysmarket.xml','curveconfig.xml','conventions.xml','market_20160205_flat.txt')
    sources=(dict(result.eur.closure.source_hashes),dict(result.gbp.source_hashes),
             dict(result.credit.source_hashes),dict(result.portfolio_t0.eur_source_hashes),
             dict(result.portfolio_t0.gbp_fx_source_hashes))
    for name in common:
        expected=sha256((NATIVE/name).read_bytes()).hexdigest()
        assert all(x[name]==expected for x in sources)
    assert result.portfolio_t0.portfolio_sha256==sha256((NATIVE/'portfolio_swap.xml').read_bytes()).hexdigest()
    entries=dict(result.source_entrypoints)
    assert entries['native:ore.xml']==sha256((NATIVE/'ore.xml').read_bytes()).hexdigest()
    assert entries['pinned:ore.xml']==sha256((PINNED/'ore.xml').read_bytes()).hexdigest()
    assert entries['native:ore.xml']!=entries['pinned:ore.xml']
    for root,label in ((NATIVE,'native'),(PINNED,'pinned')):
        assert entries[f'{label}:portfolio_swap.xml']==sha256((root/'portfolio_swap.xml').read_bytes()).hexdigest()
        assert entries[f'{label}:pricingengine.xml']==sha256((root/'pricingengine.xml').read_bytes()).hexdigest()
    assert result.portfolio_t0.pricing_engine_sha256==entries['native:pricingengine.xml']
    shared=tuple((name,sources[0][name]) for name in common)
    expected=sha256(repr((shared,result.model_inputs.source_sha256,
        result.source_entrypoints,result.credit.named_roles,result.gbp.named_roles)).encode()).hexdigest()
    assert result.source_market_sha256==expected


def test_changed_simulation_rejected_before_market_run(tmp_path):
    for name in ('simulation.xml',):
        copy2(NATIVE/name,tmp_path/name)
    path=tmp_path/'simulation.xml'
    path.write_bytes(path.read_bytes().replace(b'<Samples>1000</Samples>',b'<Samples>1001</Samples>'))
    with pytest.raises(UnsupportedInputError,match='Parameters/Samples differs'):
        run_minimal_setup_market_model_diagnostic(tmp_path,PINNED)


def test_changed_selected_portfolio_rejected_before_market_use(tmp_path,monkeypatch):
    for name in ('simulation.xml','ore.xml','portfolio_swap.xml','pricingengine.xml'):
        copy2(NATIVE/name,tmp_path/name)
    portfolio=tmp_path/'portfolio_swap.xml'
    portfolio.write_bytes(portfolio.read_bytes().replace(b'Swap_20y',b'Swap_20z'))
    monkeypatch.setattr('ingot.adapters.scenario_inputs.minimal_setup_diagnostic.build_minimal_setup_actual_eur_basket',
                        lambda *args,**kwargs: pytest.fail('market builder used before portfolio guard'))
    with pytest.raises(UnsupportedInputError,match='portfolio terms differ'):
        run_minimal_setup_market_model_diagnostic(tmp_path,PINNED)


def test_changed_selected_engine_rejected_before_market_use(tmp_path,monkeypatch):
    for name in ('simulation.xml','ore.xml','portfolio_swap.xml','pricingengine.xml'):
        copy2(NATIVE/name,tmp_path/name)
    engine=tmp_path/'pricingengine.xml'
    engine.write_bytes(engine.read_bytes().replace(b'DiscountingSwapEngine',b'WrongSwapEngine'))
    monkeypatch.setattr('ingot.adapters.scenario_inputs.minimal_setup_diagnostic.build_minimal_setup_actual_eur_basket',
                        lambda *args,**kwargs: pytest.fail('market builder used before engine guard'))
    with pytest.raises(UnsupportedInputError,match='requires DiscountedCashflows/DiscountingSwapEngine'):
        run_minimal_setup_market_model_diagnostic(tmp_path,PINNED)
