"""Source partitions must preserve identity and reject unrepresented economics."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from ingot.adapters.product_inputs.exposure_fx_forward_partition import compile_exposure_fx_forward_partition
from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio, require_exposure_engine,
)
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.scenario_inputs.exposure_portfolio_mark_composition import merge_exposure_partition_marks
from ingot.errors import UnsupportedInputError
from ingot.scenario_identity import ScenarioIdentity


def _assembly(tmp_path, xml):
    portfolio=tmp_path/"arbitrary_book.xml";portfolio.write_text("<Portfolio>"+xml+"</Portfolio>")
    engine=tmp_path/"arbitrary_engine.xml";engine.write_text(
        '<PricingEngines><Product type="FxForward"><Model>DiscountedCashflows</Model>'
        '<Engine>DiscountingFxForwardEngine</Engine><EngineParameters/></Product></PricingEngines>')
    conventions=tmp_path/"conventions.xml";conventions.write_text(
        '<Conventions><FX><Id>FX-GENERIC-EUR-USD</Id><SourceCurrency>EUR</SourceCurrency>'
        '<TargetCurrency>USD</TargetCurrency><SpotDays>2</SpotDays><PointsFactor>10000</PointsFactor>'
        '<AdvanceCalendar>TARGET</AdvanceCalendar></FX></Conventions>')
    files={"portfolioFile":portfolio,"pricingEnginesFile":engine,"conventionsFile":conventions}
    return SimpleNamespace(asof=date(2026,12,8),source_files=files,
        source_sha256={name:sha256(path.read_bytes()).hexdigest() for name,path in files.items()},
        assert_sources_unchanged=lambda:None)


def _swap(id,index):
    return f'<Trade id="{id}"><TradeType>Swap</TradeType><SwapData><LegData>' \
        '<LegType>Fixed</LegType><Currency>EUR</Currency></LegData><LegData>' \
        f'<LegType>Floating</LegType><Currency>EUR</Currency><FloatingLegData><Index>{index}</Index>' \
        '</FloatingLegData></LegData></SwapData></Trade>'


_FX='<Trade id="forward"><TradeType>FxForward</TradeType><Envelope><CounterParty>CP</CounterParty>' \
    '<NettingSetId>NS</NettingSetId><AdditionalFields/></Envelope><FxForwardData>' \
    '<ValueDate>2026-12-18</ValueDate><BoughtCurrency>EUR</BoughtCurrency><BoughtAmount>1000000</BoughtAmount>' \
    '<SoldCurrency>USD</SoldCurrency><SoldAmount>1200000</SoldAmount></FxForwardData></Trade>'


def test_source_order_partition_classifies_overnight_and_term_without_filename(tmp_path):
    assembly=_assembly(tmp_path,_swap("overnight","EUR-EONIA")+_FX+
        '<Trade id="caps"><TradeType>CapFloor</TradeType></Trade>'+_swap("term","EUR-EURIBOR-6M"))
    result=partition_exposure_portfolio(assembly)
    assert result.trade_ids==("overnight","forward","caps","term")
    assert result.select(ExposureTradeKind.OVERNIGHT_SWAP)==("overnight",)
    assert result.select(ExposureTradeKind.TERM_SWAP)==("term",)
    assert result.select(ExposureTradeKind.FX_FORWARD)==("forward",)
    assert result.select(ExposureTradeKind.CAPFLOOR)==("caps",)
    book=compile_exposure_fx_forward_partition(assembly,("forward",))
    assert book.source_sha256==result.source_sha256
    # Native conventional payment lag advances the actual selected calendar;
    # no fixed currency pair or source file identifier.
    assert book.settlement_dates=={"forward":date(2026,12,22)}
    assert book.trades[0].bought_amount==1e6


@pytest.mark.parametrize("mutation,match",[
    ("<FxIndex>FX-ECB-EUR-USD</FxIndex>","settlement fields"),
    ("<Settlement>Cash</Settlement>","Settlement"),
    ("<ValueDate>2026-12-21</ValueDate>","settlement fields"),
])
def test_source_fx_forward_partition_rejects_unrepresented_fields(tmp_path,mutation,match):
    assembly=_assembly(tmp_path,_FX.replace("</FxForwardData>",mutation+"</FxForwardData>"))
    with pytest.raises(UnsupportedInputError,match=match):
        compile_exposure_fx_forward_partition(assembly,("forward",))


def test_duplicate_source_ids_and_changed_source_hash_rejected(tmp_path):
    assembly=_assembly(tmp_path,_FX+_FX)
    with pytest.raises(UnsupportedInputError,match="invalid source exposure trade partition"):
        partition_exposure_portfolio(assembly)
    assembly.source_files["portfolioFile"].write_text("<Portfolio>"+_FX+"</Portfolio>")
    with pytest.raises(UnsupportedInputError,match="hash differs"):
        partition_exposure_portfolio(assembly)


def test_duplicate_engine_field_rejected(tmp_path):
    assembly=_assembly(tmp_path,_FX)
    engine=assembly.source_files["pricingEnginesFile"]
    engine.write_text(engine.read_text().replace("</Product>","<Model>DiscountedCashflows</Model></Product>"))
    assembly.source_sha256["pricingEnginesFile"]=sha256(engine.read_bytes()).hexdigest()
    with pytest.raises(UnsupportedInputError,match="unsupported selected"):
        require_exposure_engine(assembly,"FxForward","DiscountedCashflows","DiscountingFxForwardEngine")


def test_mark_composition_requires_exact_ids_dates_paths_model_and_active_maturity():
    asof,maturity=date(2026,12,8),date(2026,12,9)
    days=(asof,maturity)
    identity=ScenarioIdentity("one-run","EUR","EUR","LGM",asof,"ACT/365F",(1,2))
    market=SimpleNamespace(paths=SimpleNamespace(identity=identity,model_spec_fingerprint="model",
                          grid=SimpleNamespace(calendar_dates=days)))
    run=SimpleNamespace(assembly=SimpleNamespace(asof=asof,assert_sources_unchanged=lambda:None),
        calibrated_run=SimpleNamespace(pricing_market=market))
    def part(id):
        return ExposureLinearPortfolioMarks({id:np.ones((2,2))},{id:maturity},days,identity,"model")
    a,b=part("a"),part("b")
    complete=merge_exposure_partition_marks(run,("b","a"),(a,b))
    assert tuple(complete)==("b","a")
    for wrong in (replace(b,identity=replace(identity,path_ids=(2,1))), replace(b,model_spec_fingerprint="other"),
                  replace(b,dates=(asof,date(2026,12,10))),a):
        with pytest.raises(UnsupportedInputError,match="exact source scenario identity"):
            merge_exposure_partition_marks(run,("a","b"),(a,wrong))
    with pytest.raises(UnsupportedInputError,match="every assigned source trade"):
        merge_exposure_partition_marks(run,("a","b"),(a,))
    with pytest.raises(UnsupportedInputError,match="future trade maturities"):
        merge_exposure_partition_marks(run,("b",),(replace(b,maturity_by_trade={"b":asof}),))


def test_explicit_unrepresented_family_rejected_before_any_supported_pricing(tmp_path, monkeypatch):
    from ingot.adapters.scenario_inputs import exposure_heterogeneous_marks as hetero
    assembly=_assembly(tmp_path,_FX+'<Trade id="exercise"><TradeType>Swaption</TradeType></Trade>')
    monkeypatch.setitem(hetero._DISPATCH,ExposureTradeKind.FX_FORWARD,
                        lambda *_:pytest.fail("must not partly price unsupported book"))
    with pytest.raises(UnsupportedInputError,match="unsupported heterogeneous mark families: exercise"):
        hetero.price_exposure_heterogeneous_marks(SimpleNamespace(assembly=assembly))


def test_selected_nonfollowing_fx_payment_convention_rejected(tmp_path):
    assembly=_assembly(tmp_path,_FX)
    path=assembly.source_files["conventionsFile"]
    path.write_text(path.read_text().replace("</FX>","<Convention>Preceding</Convention></FX>"))
    assembly.source_sha256["conventionsFile"]=sha256(path.read_bytes()).hexdigest()
    with pytest.raises(UnsupportedInputError,match="Following settlement"):
        compile_exposure_fx_forward_partition(assembly,("forward",))


def test_fixed_only_swap_has_its_own_supported_contract(tmp_path):
    assembly=_assembly(tmp_path,'<Trade id="fixed"><TradeType>Swap</TradeType><SwapData>'
        '<LegData><LegType>Fixed</LegType><Currency>GBP</Currency></LegData>'
        '</SwapData></Trade>')
    assert partition_exposure_portfolio(assembly).select(ExposureTradeKind.FIXED_SWAP)==("fixed",)


def test_ccs_partition_rejects_altered_engine_before_compilation(tmp_path):
    from ingot.adapters.product_inputs.exposure_ccs_partition import compile_exposure_ccs_partition
    assembly=_assembly(tmp_path,'<Trade id="ccs"><TradeType>Swap</TradeType><SwapData>'
        '<LegData><LegType>Fixed</LegType><Currency>GBP</Currency></LegData>'
        '<LegData><LegType>Fixed</LegType><Currency>CHF</Currency></LegData></SwapData></Trade>')
    assert partition_exposure_portfolio(assembly).select(ExposureTradeKind.CCS)==("ccs",)
    with pytest.raises(UnsupportedInputError,match="unsupported selected CrossCurrencySwap"):
        compile_exposure_ccs_partition(assembly,("ccs",))
