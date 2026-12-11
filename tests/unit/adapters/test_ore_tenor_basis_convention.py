"""Native source convention defaults and overrides remain distinct."""
from xml.etree import ElementTree as ET

from ingot.adapters.ore_curve_inputs import _tenor_basis_convention


def test_native_term_basis_omitted_fields():
    root=ET.fromstring('''<Conventions><TenorBasisSwap><Id>basis</Id>
        <PayIndex>GBP-LIBOR-6M</PayIndex><ReceiveIndex>GBP-LIBOR-3M</ReceiveIndex>
    </TenorBasisSwap></Conventions>''')
    parsed=_tenor_basis_convention(root,'basis')
    assert parsed.receive_frequency=='3M' and parsed.spread_on_receive
    assert not parsed.include_spread and parsed.subperiod_coupon_type=='Compounding'


def test_native_term_basis_explicit_fields_preserved():
    root=ET.fromstring('''<Conventions><TenorBasisSwap><Id>basis</Id>
        <PayIndex>USD-LIBOR-6M</PayIndex><ReceiveIndex>USD-LIBOR-3M</ReceiveIndex>
        <ReceiveFrequency>6M</ReceiveFrequency><SpreadOnRec>false</SpreadOnRec>
        <IncludeSpread>true</IncludeSpread><SubPeriodsCouponType>Averaging</SubPeriodsCouponType>
    </TenorBasisSwap></Conventions>''')
    parsed=_tenor_basis_convention(root,'basis')
    assert parsed.receive_frequency=='6M' and not parsed.spread_on_receive
    assert parsed.include_spread and parsed.subperiod_coupon_type=='Averaging'


def test_native_term_basis_unrepresented_pay_frequency_rejected():
    import pytest
    from ingot.errors import UnsupportedInputError
    root=ET.fromstring('''<Conventions><TenorBasisSwap><Id>basis</Id>
        <PayIndex>GBP-LIBOR-6M</PayIndex><ReceiveIndex>GBP-LIBOR-3M</ReceiveIndex>
        <PayFrequency>1Y</PayFrequency>
    </TenorBasisSwap></Conventions>''')
    with pytest.raises(UnsupportedInputError,match="PayFrequency"):
        _tenor_basis_convention(root,'basis')


def test_native_overnight_basis_preserves_explicit_quarterly_coupon_frequencies():
    root=ET.fromstring('''<Conventions><TenorBasisSwap><Id>basis</Id>
        <PayIndex>USD-FedFunds</PayIndex><ReceiveIndex>USD-SOFR</ReceiveIndex>
        <PayFrequency>3M</PayFrequency><ReceiveFrequency>3M</ReceiveFrequency>
        <SpreadOnRec>true</SpreadOnRec><IncludeSpread>false</IncludeSpread>
        <SubPeriodsCouponType>Compounding</SubPeriodsCouponType>
    </TenorBasisSwap></Conventions>''')
    terms=_tenor_basis_convention(root,'basis')
    assert terms.pay_frequency=='3M'
    assert terms.receive_frequency=='3M'


def test_compounded_overnight_basis_uses_quarterly_overnight_legs():
    import QuantLib as ql
    from ingot.conventions.indices import resolve_index
    from ingot.market_builders.tenor_basis import (
        _resolved_tenor_basis, fair_overnight_tenor_basis_quote,
    )
    from ingot.market_types import ResolvedTenorBasisConventionSpec

    asof=ql.Date(10,2,2025)
    old=ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate=asof
    try:
        curve=ql.FlatForward(asof,0.04,ql.Actual365Fixed())
        terms=ResolvedTenorBasisConventionSpec(
            "USD-SOFR-FedFunds-3M-BASIS","USD-FedFunds","USD-SOFR",
            "3M","3M",True,False,"Compounding")
        assert resolve_index(terms.pay_index).overnight
        assert resolve_index(terms.receive_index).overnight
        maturity,pay_leg,_,receive_coupons,_=_resolved_tenor_basis(
            ql.Period(6,ql.Months),curve,curve,curve,asof,terms,{})
        assert maturity==ql.Date(11,8,2025)
        assert len(pay_leg)==len(receive_coupons)==2
        assert all(abs(row.spread_accrual_fraction-0.25)<0.01 for row in receive_coupons)
        resolved_maturity,spread=fair_overnight_tenor_basis_quote(
            ql.Period(6,ql.Months),curve,curve,curve,asof,terms,{})
        assert resolved_maturity==maturity
        assert abs(spread)<1e-10
    finally:
        ql.Settings.instance().evaluationDate=old
