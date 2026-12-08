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
