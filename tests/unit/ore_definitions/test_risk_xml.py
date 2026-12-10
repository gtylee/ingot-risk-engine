"""Small raw fragments following pinned ORE sensitivity and stress inputs."""
import pytest

from ingot.ore_definitions import (
    RiskDefinitionError, parse_sensitivity_xml, parse_stress_xml,
)


SENSITIVITY = """<SensitivityAnalysis>
  <DiscountCurves><DiscountCurve ccy="EUR">
    <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
    <ShiftSize key="IR_FD">0.001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
    <ShiftScheme key="IR_FD">Central</ShiftScheme><ShiftTenors>6M,1Y</ShiftTenors>
  </DiscountCurve></DiscountCurves>
  <FxVolatilities><FxVolatility ccypair="USDEUR">
    <ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize>
    <ShiftExpiries>1Y,2Y</ShiftExpiries><ShiftStrikes />
  </FxVolatility></FxVolatilities>
  <ComputeGamma>true</ComputeGamma>
  <CrossGammaFilter><Pair>DiscountCurve/EUR,FxSpot/USDEUR</Pair></CrossGammaFilter>
</SensitivityAnalysis>"""

STRESS = """<StressTesting><UseSpreadedTermStructures>false</UseSpreadedTermStructures>
  <StressTest id="parallel_rates"><ParShifts><IRCurves>true</IRCurves></ParShifts>
    <DiscountCurves><DiscountCurve ccy="EUR"><ShiftType>Absolute</ShiftType>
      <Shifts>0.01,0.02</Shifts><ShiftTenors>6M,1Y</ShiftTenors>
    </DiscountCurve></DiscountCurves>
    <FxSpots><FxSpot ccypair="USDEUR"><ShiftType>Relative</ShiftType>
      <ShiftSize>0.01</ShiftSize></FxSpot></FxSpots>
    <SwaptionVolatilities><SwaptionVolatility ccy="EUR">
      <ShiftType>Absolute</ShiftType><ShiftExpiries>1Y</ShiftExpiries>
      <ShiftTerms>5Y</ShiftTerms><Shifts><Shift>0.001</Shift>
      <Shift expiry="1Y" term="5Y">0.002</Shift></Shifts>
    </SwaptionVolatility></SwaptionVolatilities>
  </StressTest>
</StressTesting>"""


def test_sensitivity_preserves_unresolved_native_fields():
    parsed = parse_sensitivity_xml(SENSITIVITY)
    assert parsed.compute_gamma is True
    assert parsed.cross_gamma_filter == (("DiscountCurve/EUR", "FxSpot/USDEUR"),)
    assert [(s.family, s.qualifier) for s in parsed.shifts] == [
        ("DiscountCurves", "EUR"), ("FxVolatilities", "USDEUR")]
    rate = parsed.shifts[0]
    assert rate.shift_size == 0.0001
    assert rate.keyed_shift_sizes == (("IR_FD", 0.001),)
    assert rate.keyed_shift_schemes == (("IR_FD", "Central"),)
    assert rate.tenors == ("6M", "1Y")
    assert parsed.shifts[1].strikes == ()
    assert '<ShiftSize key="IR_FD">' in rate.source_xml


def test_stress_case_groups_simultaneous_shifts_and_buckets():
    parsed = parse_stress_xml(STRESS)
    case, = parsed.cases
    assert case.name == "parallel_rates"
    assert case.par_ir_curves is True
    assert len(case.shifts) == 3
    assert case.shifts[0].values == (0.01, 0.02)
    assert case.shifts[0].tenors == ("6M", "1Y")
    assert case.shifts[1].shift_type == "Relative"
    assert case.shifts[2].bucket_values == (
        ((), (0.001,)), ((('expiry', '1Y'), ('term', '5Y')), (0.002,)))


def test_par_conversion_and_relative_vol_request_are_preserved():
    xml = SENSITIVITY.replace('<ShiftTenors>6M,1Y</ShiftTenors>', '''
      <ShiftTenors>6M,1Y</ShiftTenors><ParConversion>
        <Instruments>OIS,OIS</Instruments><SingleCurve>true</SingleCurve>
        <Conventions><Convention id="OIS">EUR-OIS</Convention></Conventions>
      </ParConversion>''').replace('<ShiftStrikes />', '<ShiftStrikes /><IsRelative>false</IsRelative>')
    parsed = parse_sensitivity_xml(xml)
    assert '<Convention id="OIS">EUR-OIS</Convention>' in parsed.shifts[0].par_conversion_xml
    assert parsed.shifts[1].is_relative is False


def test_sensitivity_parses_credit_curve_buckets_with_explicit_currency_and_par_recipe():
    parsed = parse_sensitivity_xml('''<SensitivityAnalysis>
      <CreditCurves><CreditCurve name="BANK-A"><Currency>USD</Currency>
        <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
        <ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,5Y</ShiftTenors>
        <ParConversion><Instruments>CDS,CDS</Instruments><SingleCurve>false</SingleCurve>
          <Conventions><Convention id="CDS">CDS-STANDARD</Convention></Conventions>
        </ParConversion>
      </CreditCurve></CreditCurves><ComputeGamma>false</ComputeGamma>
    </SensitivityAnalysis>''')
    (credit,) = parsed.shifts
    assert credit.family == "CreditCurves"
    assert credit.qualifier == "BANK-A"
    assert credit.currency == "USD"
    assert credit.tenors == ("1Y", "5Y")
    assert '<Convention id="CDS">CDS-STANDARD</Convention>' in credit.par_conversion_xml


@pytest.mark.parametrize("xml", [
    SENSITIVITY.replace("<ShiftType>Absolute</ShiftType>", "<ShiftType>Multiplicative</ShiftType>"),
    SENSITIVITY.replace('<ShiftSize key="IR_FD">0.001</ShiftSize>', '<ShiftSize key="IR_FD">nan</ShiftSize>'),
    SENSITIVITY.replace('<ShiftScheme key="IR_FD">Central</ShiftScheme>', '<ShiftScheme key="IR_FD">Unknown</ShiftScheme>'),
    SENSITIVITY.replace('<ShiftTenors>6M,1Y</ShiftTenors>', '<ShiftTenors>6M,,1Y</ShiftTenors>'),
    SENSITIVITY.replace('<ComputeGamma>true</ComputeGamma>', '<ComputeGamma>maybe</ComputeGamma>'),
    SENSITIVITY.replace('</SensitivityAnalysis>', '<RecalibrateModels>true</RecalibrateModels></SensitivityAnalysis>'),
    SENSITIVITY.replace('<Pair>DiscountCurve/EUR,FxSpot/USDEUR</Pair>', '<Pair>DiscountCurve/EUR</Pair>'),
    SENSITIVITY.replace('</SensitivityAnalysis>', '<ParConversionMatrixRegularisation>Error</ParConversionMatrixRegularisation></SensitivityAnalysis>'),
])
def test_sensitivity_rejects_unsupported_or_ambiguous(xml):
    with pytest.raises(RiskDefinitionError):
        parse_sensitivity_xml(xml)


@pytest.mark.parametrize("xml", [
    STRESS.replace('<Shifts>0.01,0.02</Shifts>', '<Shifts>0.01</Shifts>'),
    STRESS.replace('<ShiftSize>0.01</ShiftSize>', '<Shifts>0.01</Shifts>'),
    STRESS.replace('<ShiftSize>0.01</ShiftSize>', '<ShiftSize>0.01</ShiftSize><Shifts>0.01</Shifts>'),
    STRESS.replace('<Shift expiry="1Y" term="5Y">', '<Shift expiry="1Y">'),
    STRESS.replace('id="parallel_rates"', 'id=""'),
    STRESS.replace('</StressTesting>', '<Unexpected /></StressTesting>'),
])
def test_stress_rejects_unsupported_or_ambiguous(xml):
    with pytest.raises(RiskDefinitionError):
        parse_stress_xml(xml)
