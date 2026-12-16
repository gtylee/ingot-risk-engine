from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import _ordinary_ois_swap


def _trade(overnight_arrears="false", gearing=""):
    gear = f"<Gearings><Gearing>{gearing}</Gearing></Gearings>" if gearing else ""
    return ET.fromstring(f"""<Trade id="OIS">
      <TradeType>Swap</TradeType><SwapData>
        <LegData><LegType>Floating</LegType><Payer>false</Payer><Currency>EUR</Currency>
          <Notionals><Notional>10000000</Notional></Notionals><DayCounter>A360</DayCounter>
          <PaymentConvention>F</PaymentConvention><FloatingLegData>
            <Index>EUR-EONIA</Index><Spreads><Spread>0.0001</Spread></Spreads>{gear}
            <IsInArrears>{overnight_arrears}</IsInArrears><FixingDays>0</FixingDays>
          </FloatingLegData><ScheduleData><Rules><StartDate>20160209</StartDate><EndDate>20260209</EndDate>
            <Tenor>1Y</Tenor><Calendar>TARGET</Calendar><Convention>MF</Convention><TermConvention>MF</TermConvention>
            <Rule>Forward</Rule><EndOfMonth /></Rules></ScheduleData>
        </LegData>
        <LegData><LegType>Floating</LegType><Payer>true</Payer><Currency>EUR</Currency>
          <Notionals><Notional>10000000</Notional></Notionals><DayCounter>A360</DayCounter>
          <PaymentConvention>MF</PaymentConvention><FloatingLegData>
            <Index>EUR-EURIBOR-1M</Index><Spreads><Spread>0</Spread></Spreads>
            <IsInArrears>false</IsInArrears><FixingDays>2</FixingDays>
          </FloatingLegData><ScheduleData><Rules><StartDate>20160209</StartDate><EndDate>20260209</EndDate>
            <Tenor>1M</Tenor><Calendar>TARGET</Calendar><Convention>MF</Convention><TermConvention>MF</TermConvention>
            <Rule>Forward</Rule><EndOfMonth /></Rules></ScheduleData>
        </LegData>
      </SwapData></Trade>""")


def test_ordinary_ois_selector_admits_only_plain_term_ois_shape():
    assert _ordinary_ois_swap(_trade())
    assert not _ordinary_ois_swap(_trade(gearing="1E-16"))
    assert not _ordinary_ois_swap(_trade(overnight_arrears="true"))


def test_ordinary_ois_selector_rejects_second_overnight_leg():
    trade = _trade()
    trade.find("./SwapData/LegData[2]/FloatingLegData/Index").text = "EUR-EONIA"
    assert not _ordinary_ois_swap(trade)
