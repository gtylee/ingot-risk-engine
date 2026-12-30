"""The source adapter must not silently flatten distinct legal identities."""
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_collateral_request_xml import _parse_netting_sets
from ingot.adapters.ore_netting_identity import ore_netting_definitions, ore_netting_id
from ingot.collateral.ore_request_errors import UnsupportedOreCollateralRequest
from ingot.errors import UnsupportedInputError


@pytest.mark.parametrize("flat", ["", "<NettingSetId>DECOY</NettingSetId>"])
def test_nested_netting_id_has_native_precedence(flat):
    env = ET.fromstring(f"<Envelope>{flat}<NettingSetDetails><NettingSetId>REAL</NettingSetId>"
                        "<LegalEntityId/></NettingSetDetails></Envelope>")
    assert ore_netting_id(env) == "REAL"


@pytest.mark.parametrize("field", ["AgreementType", "CallType", "InitialMarginType", "LegalEntityId"])
def test_qualified_identity_is_not_flattened(field):
    root = ET.fromstring("<NettingSetDefinitions>"
                         "<NettingSet><NettingSetId>SAME</NettingSetId>"
                         "<NettingSetDetails><NettingSetId>SAME</NettingSetId>"
                         f"<{field}>A</{field}></NettingSetDetails></NettingSet>"
                         "<NettingSet><NettingSetId>SAME</NettingSetId>"
                         "<NettingSetDetails><NettingSetId>SAME</NettingSetId>"
                         f"<{field}>B</{field}></NettingSetDetails></NettingSet>"
                         "</NettingSetDefinitions>")
    with pytest.raises(UnsupportedInputError, match=f"qualified NettingSetDetails {field}"):
        ore_netting_definitions(root)


def test_native_precedence_cannot_mask_duplicate_effective_keys():
    root = ET.fromstring("<NettingSetDefinitions><NettingSet><NettingSetId>REAL</NettingSetId></NettingSet>"
                         "<NettingSet><NettingSetId>DECOY</NettingSetId><NettingSetDetails>"
                         "<NettingSetId>REAL</NettingSetId></NettingSetDetails></NettingSet>"
                         "</NettingSetDefinitions>")
    with pytest.raises(UnsupportedInputError, match="duplicate netting set REAL"):
        ore_netting_definitions(root)


@pytest.mark.parametrize("nested", ["<NettingSetDetails/>",
                                    "<NettingSetDetails><NettingSetId/><NettingSetId>REAL</NettingSetId>"
                                    "</NettingSetDetails>"])
def test_malformed_nested_identity_does_not_fall_back(nested):
    root = ET.fromstring(f"<Envelope><NettingSetId>DECOY</NettingSetId>{nested}</Envelope>")
    with pytest.raises(UnsupportedInputError, match="NettingSetId|NettingSetDetails"):
        ore_netting_id(root)


def _active_csa(extra=""):
    return ET.fromstring("<NettingSetDefinitions><NettingSet><NettingSetId>REAL</NettingSetId>"
                         "<ActiveCSAFlag>true</ActiveCSAFlag><CSADetails>"
                         "<CSACurrency>EUR</CSACurrency><Index>EUR-EONIA</Index>"
                         "<EligibleCollaterals><Currencies><Currency>EUR</Currency></Currencies>"
                         f"</EligibleCollaterals>{extra}</CSADetails></NettingSet></NettingSetDefinitions>")


def test_native_defaulted_active_csa_economic_terms():
    minimal, = _parse_netting_sets(_active_csa())
    explicit, = _parse_netting_sets(_active_csa(
        "<Bilateral>Bilateral</Bilateral><MarginPeriodOfRisk>2W</MarginPeriodOfRisk>"
        "<MarginingFrequency><CallFrequency>1D</CallFrequency><PostFrequency>1D</PostFrequency>"
        "</MarginingFrequency><IndependentAmount><IndependentAmountHeld>0</IndependentAmountHeld>"
        "<IndependentAmountType>FIXED</IndependentAmountType></IndependentAmount>"
        "<ThresholdPay>0</ThresholdPay><ThresholdReceive>0</ThresholdReceive>"
        "<MinimumTransferAmountPay>0</MinimumTransferAmountPay>"
        "<MinimumTransferAmountReceive>0</MinimumTransferAmountReceive>"
        "<CollateralCompoundingSpreadPay>0</CollateralCompoundingSpreadPay>"
        "<CollateralCompoundingSpreadReceive>0</CollateralCompoundingSpreadReceive>"))
    empty, = _parse_netting_sets(_active_csa(
        "<Bilateral/><MarginPeriodOfRisk/><MarginingFrequency/><IndependentAmount/><ThresholdPay/>"))
    assert minimal == explicit == empty
    assert minimal.margin_period_days == 14 and minimal.bilateral


@pytest.mark.parametrize("field,value", [("ThresholdPay", "nonsense"), ("ThresholdReceive", "nan"), ("ThresholdPay", "1_000"),
                                         ("MinimumTransferAmountPay", "-1"),
                                         ("CollateralCompoundingSpreadPay", "inf"),
                                         ("IndependentAmount", "<IndependentAmountHeld>invalid</IndependentAmountHeld>")])
def test_invalid_explicit_number_never_defaults(field, value):
    with pytest.raises(UnsupportedOreCollateralRequest, match="must be numeric|must be finite"):
        _parse_netting_sets(_active_csa(f"<{field}>{value}</{field}>"))


def test_duplicate_defaultable_field_is_refused():
    with pytest.raises(UnsupportedOreCollateralRequest, match="ThresholdPay appears more than once"):
        _parse_netting_sets(_active_csa("<ThresholdPay/><ThresholdPay>0</ThresholdPay>"))
