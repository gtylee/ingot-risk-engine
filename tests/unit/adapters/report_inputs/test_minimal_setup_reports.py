
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
import csv
from io import StringIO
from pathlib import Path

import pytest

from ingot.errors import UnsupportedInputError
from ingot.adapters.report_inputs import minimal_setup_reports as report_module
from ingot.adapters.report_inputs.minimal_setup_reports import (
    _analytic_contract, render_original_minimal_setup_reports)
from ingot.adapters.minimal_setup_request import resolve_minimal_setup_request


NATIVE=NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PINNED=PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def _rows(text):
    return list(csv.DictReader(StringIO(text)))


def test_original_report_bundle_has_computed_pricing_and_all_curve_roles():
    bundle=render_original_minimal_setup_reports(NATIVE,PINNED)
    assert bundle.requested_analytics==('npv','cashflow','curves','simulation','xva')
    assert set(bundle.reports)=={'npv.csv','flows.csv','curves.csv'}
    assert [name for name,_ in bundle.blocked_analytics]==['simulation','xva']
    assert bundle.unavailable_report_details[0][0]=='curves:today_market_calibration'
    npv=_rows(bundle.reports['npv.csv'])
    flows=_rows(bundle.reports['flows.csv'])
    curves=_rows(bundle.reports['curves.csv'])
    assert len(npv)==1 and len(flows)==60 and len(curves)==240
    assert tuple(flows[0])==(
        '#TradeId','Type','CashflowNo','LegNo','PayDate','FlowType','Amount','Currency',
        'Coupon','Accrual','AccrualStartDate','AccrualEndDate','AccruedAmount','fixingDate',
        'fixingValue','Notional','DiscountFactor','PresentValue','FXRate(Local-Base)',
        'PresentValue(Base)','BaseCurrency','FloorStrike','CapStrike','FloorVolatility',
        'CapVolatility','EffectiveFloorVolatility','EffectiveCapVolatility')
    assert all(row['EffectiveFloorVolatility']==row['EffectiveCapVolatility']=='#N/A'
               for row in flows)
    assert npv[0]['#TradeId']=='Swap_20y'
    assert npv[0]['NPV']=='1335.214177'
    assert npv[0]['Maturity']=='2036-03-03'
    assert flows[0]['LegNo']=='0' and flows[20]['LegNo']=='1'
    assert flows[20]['FlowType']=='InterestProjected'
    assert abs(sum(float(row['PresentValue']) for row in flows)-float(npv[0]['NPV']))<1e-6
    assert curves[0]['Date']=='2016-03-07'
    assert curves[12]['#Tenor']=='1Y1M'
    assert set(curves[0])=={'#Tenor','Date','EUR','GBP','BANK_EUR_BORROW',
        'BANK_EUR_LEND','EUR-EONIA','EUR-EURIBOR-6M','GBP-LIBOR-3M',
        'GBP-LIBOR-6M','GBP-SONIA','BANK','CPTY_A','CPTY_B'}
    for row in curves:
        assert row['EUR']==row['BANK_EUR_BORROW']==row['BANK_EUR_LEND']==row['EUR-EONIA']
        assert row['GBP']==row['GBP-SONIA']
        assert row['GBP-LIBOR-3M']==row['GBP-LIBOR-6M']
        assert row['CPTY_A']==row['CPTY_B']


def test_deterministic_market_view_reuses_the_selected_curve_closures(monkeypatch):
    from ingot.adapters.product_inputs import minimal_setup_portfolio as portfolio_module

    calls = {"eur": 0, "gbp": 0}
    eur_builder = report_module.build_minimal_setup_eur_closure
    gbp_builder = report_module.build_minimal_setup_gbp_fx_closure

    def build_eur(*args, **kwargs):
        calls["eur"] += 1
        return eur_builder(*args, **kwargs)

    def build_gbp(*args, **kwargs):
        calls["gbp"] += 1
        return gbp_builder(*args, **kwargs)

    def unexpected_portfolio_eur(*args, **kwargs):
        raise AssertionError("portfolio valuation rebuilt an already selected EUR closure")

    def unexpected_portfolio_gbp(*args, **kwargs):
        raise AssertionError("portfolio valuation rebuilt an already selected GBP closure")

    monkeypatch.setattr(report_module, "build_minimal_setup_eur_closure", build_eur)
    monkeypatch.setattr(report_module, "build_minimal_setup_gbp_fx_closure", build_gbp)
    monkeypatch.setattr(portfolio_module, "build_minimal_setup_eur_closure",
                        unexpected_portfolio_eur)
    monkeypatch.setattr(portfolio_module, "build_minimal_setup_gbp_fx_closure",
                        unexpected_portfolio_gbp)

    market = report_module._deterministic_market_view(NATIVE, PINNED)
    assert calls == {"eur": 1, "gbp": 1}
    assert market.portfolio_t0.npv == pytest.approx(1335.21417664428, abs=1e-8)


def test_resolved_request_reports_match_the_existing_report_bytes():
    request = resolve_minimal_setup_request(
        NATIVE / "ore.xml", working_directory=NATIVE.parent)

    direct = render_original_minimal_setup_reports(request)
    staged = render_original_minimal_setup_reports(NATIVE, PINNED)

    assert direct.reports == staged.reports
    assert direct.requested_analytics == staged.requested_analytics
    assert direct.report_analytics == staged.report_analytics
    assert direct.blocked_analytics == staged.blocked_analytics


def test_original_analytic_contract_accepts_xml_formatting_and_custom_output_names():
    original=(NATIVE/'ore.xml').read_bytes()
    selected,_=_analytic_contract(original)
    assert selected==('npv','cashflow','curves','simulation','xva')
    changed=original.replace(b'npv.csv',b'other.csv')
    assert _analytic_contract(changed)[0]==selected
    with pytest.raises(UnsupportedInputError,match='nested'):
        _analytic_contract(original.replace(
            b'<Parameter name="active">Y</Parameter>',
            b'<Parameter name="active"><Nested>Y</Nested></Parameter>',1))
