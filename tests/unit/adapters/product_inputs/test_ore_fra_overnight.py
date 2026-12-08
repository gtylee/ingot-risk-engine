"""Independent source terms and fail-closed capabilities for FRA/average overnight."""
from datetime import date
from xml.etree import ElementTree as ET
import pytest
import QuantLib as ql

from ingot.adapters.product_inputs.ore_fra_overnight import resolve_fra, resolve_overnight_leg
from ingot.errors import UnsupportedInputError


def test_fra_terms_resolve_non_eur_named_index_and_short_direction():
    trade=ET.fromstring("""
    <Trade id="arbitrary"><TradeType>ForwardRateAgreement</TradeType>
    <Envelope><CounterParty>CPTY</CounterParty><NettingSetId>SET</NettingSetId><AdditionalFields/></Envelope><ForwardRateAgreementData>
      <StartDate>2016-03-10</StartDate><EndDate>2016-06-10</EndDate>
      <Currency>GBP</Currency><Index>GBP-LIBOR-3M</Index>
      <LongShort>Short</LongShort><Strike>0.02</Strike><Notional>900000</Notional>
    </ForwardRateAgreementData></Trade>""")
    result=resolve_fra(trade)
    assert result.currency=="GBP" and result.index_name=="GBP-LIBOR-3M" and not result.long
    assert result.notional==900_000 and result.strike==.02
    index=ql.GBPLibor(ql.Period("3M"))
    assert result.fixing==date.fromisoformat(index.fixingDate(ql.Date(10,3,2016)).ISO())
    assert result.accrual==pytest.approx(92/365)
    trade.find("./ForwardRateAgreementData/Index").text="EUR-EURIBOR-3M"
    with pytest.raises(UnsupportedInputError,match="named term index"):
        resolve_fra(trade)


def test_averaged_overnight_leg_uses_source_calendar_and_day_count():
    leg=ET.fromstring("""
    <LegData>
      <Payer>false</Payer><Currency>GBP</Currency><Notionals><Notional>1000000</Notional></Notionals>
      <DayCounter>A365F</DayCounter><PaymentConvention>MF</PaymentConvention><LegType>Floating</LegType>
      <FloatingLegData><Index>GBP-SONIA</Index><Spreads><Spread>0.001</Spread></Spreads>
        <IsAveraged>true</IsAveraged><FixingDays>0</FixingDays></FloatingLegData>
      <ScheduleData><Rules><StartDate>20160209</StartDate><EndDate>20160809</EndDate>
        <Tenor>3M</Tenor><Calendar>UK</Calendar><Convention>MF</Convention><TermConvention>MF</TermConvention>
        <Rule>Backward</Rule><EndOfMonth>false</EndOfMonth></Rules></ScheduleData>
    </LegData>""")
    terms=resolve_overnight_leg(leg)
    assert terms.currency=="GBP" and terms.index_name=="GBP-SONIA" and terms.spread==.001
    assert terms.averaged is True
    assert len(terms.coupons)==2
    first=terms.coupons[0]
    assert first.start==date(2016,2,9) and first.end==date(2016,5,9)
    assert first.accrual==pytest.approx(90/365)
    assert first.fixing_dates==first.value_dates[:-1]
    floating=leg.find("FloatingLegData")
    averaging=floating.find("IsAveraged")
    averaging.text="false"
    compound=resolve_overnight_leg(leg)
    assert compound.averaged is False and compound.coupons==terms.coupons
    floating.remove(averaging)
    assert resolve_overnight_leg(leg).averaged is False
    arrears=ET.SubElement(floating,"IsInArrears")
    arrears.text="true"
    assert resolve_overnight_leg(leg).coupons==terms.coupons
    arrears.text="false"
    with pytest.raises(UnsupportedInputError,match="in-advance"):
        resolve_overnight_leg(leg)
    floating.remove(arrears)
    ET.SubElement(floating,"HasSubPeriods").text="true"
    with pytest.raises(UnsupportedInputError,match="HasSubPeriods"):
        resolve_overnight_leg(leg)


def test_exposure_fixings_reject_conflicting_source_observations(tmp_path):
    from types import SimpleNamespace
    from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
    ore=tmp_path/"ore.xml"
    ore.write_text("<ORE><Setup><Parameter name='implyTodaysFixings'>Y</Parameter></Setup></ORE>")
    path=tmp_path/"fixings.txt"
    path.write_text("2016-02-04 GBP-SONIA 0.005\n2016-02-06 GBP-SONIA 0.007\n"
                    "2016-02-04 EUR-EONIA 0.003\n")
    assembly=SimpleNamespace(asof=date(2016,2,5),entrypoint=ore,source_files={"fixingDataFile":path},
                            assert_sources_unchanged=lambda:None)
    assert load_exposure_fixings(assembly)=={("GBP-SONIA",date(2016,2,4)):.005,
                                             ("EUR-EONIA",date(2016,2,4)):.003}
    path.write_text(path.read_text()+"2016-02-04 GBP-SONIA 0.006\n")
    with pytest.raises(ValueError,match="duplicate"):
        load_exposure_fixings(assembly)


@pytest.fixture
def simple_fra_trade():
    return ET.fromstring("""
    <Trade id="renamed"><TradeType>ForwardRateAgreement</TradeType>
    <Envelope><CounterParty>CP</CounterParty><NettingSetId>NS</NettingSetId><AdditionalFields/></Envelope>
    <ForwardRateAgreementData>
      <StartDate>2016-03-10</StartDate><EndDate>2016-06-10</EndDate>
      <Currency>GBP</Currency><Index>GBP-LIBOR-3M</Index>
      <LongShort>Short</LongShort><Strike>0.02</Strike><Notional>900000</Notional>
    </ForwardRateAgreementData></Trade>""")


def test_fra_material_envelope_discount_override_fails_closed(simple_fra_trade):
    extras=simple_fra_trade.find("./Envelope/AdditionalFields")
    ET.SubElement(extras,"discount_curve").text="Yield/GBP/GBP6M"
    with pytest.raises(UnsupportedInputError,match="material source ForwardRateAgreement AdditionalFields"):
        resolve_fra(simple_fra_trade)


def test_fra_duplicate_or_unrepresented_outer_economics_fails_closed(simple_fra_trade):
    ET.SubElement(simple_fra_trade,"TradeActions")
    with pytest.raises(UnsupportedInputError,match="unsupported or duplicate source ForwardRateAgreement trade fields"):
        resolve_fra(simple_fra_trade)


def test_averaged_swap_trade_action_fails_before_compiling_leg():
    from ingot.adapters.product_inputs.ore_fra_overnight import resolve_overnight_swap
    trade=ET.fromstring("""
    <Trade id="other"><TradeType>Swap</TradeType>
      <Envelope><CounterParty>CP</CounterParty><NettingSetId>NS</NettingSetId><AdditionalFields/></Envelope>
      <SwapData><LegData/></SwapData><TradeActions><TradeAction><Type>Break</Type></TradeAction></TradeActions>
    </Trade>""")
    with pytest.raises(UnsupportedInputError,match="unsupported or duplicate source Swap trade fields"):
        resolve_overnight_swap(trade)


@pytest.mark.parametrize("kinds",[
    ["ForwardRateAgreement"],
    ["Swap","ForwardRateAgreement","Swap","ForwardRateAgreement","ForwardRateAgreement"],
    ["ForwardRateAgreement","Swap","ForwardRateAgreement","Swap","ForwardRateAgreement"],
])
def test_cli_fra_selector_is_product_capability_not_fixture_count(tmp_path,kinds):
    from ingot.adapters.original_cli_reports import select_original_cli_capability
    input_dir=tmp_path/"Input";input_dir.mkdir()
    root=ET.Element("Portfolio")
    for i,kind in enumerate(kinds):
        trade=ET.SubElement(root,"Trade",id=f"unique-{i}")
        ET.SubElement(trade,"TradeType").text=kind
    ET.ElementTree(root).write(input_dir/"arbitrary.xml")
    entrypoint=input_dir/"renamed.xml"
    entrypoint.write_text("""<ORE><Setup><Parameter name="portfolioFile">arbitrary.xml</Parameter></Setup>
    <Analytics><Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic>
    <Analytic type="simulation"><Parameter name="active">Y</Parameter></Analytic>
    <Analytic type="xva"><Parameter name="active">Y</Parameter></Analytic></Analytics></ORE>""")
    assert select_original_cli_capability(entrypoint)=="exposure_linear_lgm_original"
