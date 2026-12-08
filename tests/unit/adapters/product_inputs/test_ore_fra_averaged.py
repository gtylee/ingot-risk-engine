"""Independent source terms and fail-closed capabilities for FRA/average overnight."""
from datetime import date
from xml.etree import ElementTree as ET
import pytest
import QuantLib as ql

from ingot.adapters.product_inputs.ore_fra_averaged import resolve_fra, resolve_average_leg, source_fixings
from ingot.errors import UnsupportedInputError


def test_fra_terms_resolve_non_eur_named_index_and_short_direction():
    trade=ET.fromstring("""
    <Trade id="arbitrary"><ForwardRateAgreementData>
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
    terms=resolve_average_leg(leg)
    assert terms.currency=="GBP" and terms.index_name=="GBP-SONIA" and terms.spread==.001
    assert len(terms.coupons)==2
    first=terms.coupons[0]
    assert first.start==date(2016,2,9) and first.end==date(2016,5,9)
    assert first.accrual==pytest.approx(90/365)
    assert first.fixing_dates==first.value_dates[:-1]
    ET.SubElement(leg.find("FloatingLegData"),"HasSubPeriods").text="true"
    with pytest.raises(UnsupportedInputError,match="HasSubPeriods"):
        resolve_average_leg(leg)


def test_source_fixings_restrict_to_selected_index_and_reject_conflict(tmp_path):
    path=tmp_path/"fixings.txt"
    path.write_text("2016-02-05 GBP-SONIA 0.005\n2016-02-06 GBP-SONIA 0.007\n"
                    "2016-02-05 EUR-EONIA 0.003\n")
    assert source_fixings(path,date(2016,2,5),{"GBP-SONIA"})=={("GBP-SONIA",date(2016,2,5)):.005}
    path.write_text(path.read_text()+"2016-02-05 GBP-SONIA 0.006\n")
    with pytest.raises(UnsupportedInputError,match="conflicting"):
        source_fixings(path,date(2016,2,5),{"GBP-SONIA"})
