from datetime import date
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.market_risk_equity_ordinary import _options, _validate_engine
from ingot.errors import UnsupportedInputError


_ASOF = date(2026, 1, 15)


def _book():
    return ET.fromstring("""<Portfolio>
      <Trade id="other"><TradeType>Swap</TradeType></Trade>
      <Trade id="option"><TradeType>EquityOption</TradeType>
        <Envelope><CounterParty>C</CounterParty><NettingSetId>N</NettingSetId><AdditionalFields/></Envelope>
        <EquityOptionData>
          <Name>EXAMPLE</Name><Currency>CAD</Currency><Strike>100</Strike><Quantity>3.75</Quantity>
          <OptionData><LongShort>Short</LongShort><OptionType>Put</OptionType>
            <Style>European</Style><Settlement>Cash</Settlement><PayOffAtExpiry>false</PayOffAtExpiry>
            <ExerciseDates><ExerciseDate>15/09/2026</ExerciseDate></ExerciseDates>
            <Premiums><Premium><Amount>4.25</Amount><Currency>CAD</Currency>
              <PayDate>2026-04-15</PayDate></Premium></Premiums>
          </OptionData>
        </EquityOptionData>
      </Trade>
    </Portfolio>""")


def test_partition_is_explicit_and_terms_survive_unrelated_order():
    book = _book()
    expected, = _options(book, _ASOF, ("option",))
    book[:] = reversed(book)
    assert _options(book, _ASOF, ("option",)) == (expected,)
    assert expected.contract.currency == "CAD"
    assert expected.contract.position == -1
    assert expected.contract.quantity == 3.75
    assert expected.premium == 4.25
    assert expected.premium_date == date(2026, 4, 15)
    with pytest.raises(UnsupportedInputError, match="selected EquityOption-only partition"):
        _options(book, _ASOF, None)


@pytest.mark.parametrize("path,value,error", [
    ("Style", "Bermudan", "European cash exercise"),
    ("Settlement", "Physical", "European cash exercise"),
    ("PayOffAtExpiry", "true", "payoff overrides"),
    ("ExerciseDates/ExerciseDate", "2025-09-15", "future expiry"),
    ("Premiums/Premium/PayDate", "2026-10-15", "premium on or before"),
])
def test_unrepresented_contract_geometry_rejects(path, value, error):
    book = _book()
    book.find(f"./Trade/EquityOptionData/OptionData/{path}").text = value
    with pytest.raises(UnsupportedInputError, match=error):
        _options(book, _ASOF, ("option",))


@pytest.mark.parametrize("selection", [("missing",), ("option", "option"), ()])
def test_wrong_partition_does_not_yield_empty_success(selection):
    with pytest.raises(UnsupportedInputError, match="differs from source trade IDs"):
        _options(_book(), _ASOF, selection)


def test_pricing_engine_template_is_not_an_ordinary_pricing_parameter():
    engine = ET.fromstring("""<PricingEngines><Product type="EquityOption">
      <Model>BlackScholesMerton</Model><Engine>AnalyticEuropeanEngine</Engine>
      <ModelParameters/>
      <EngineParameters><Parameter name="SensitivityTemplate">template</Parameter></EngineParameters>
    </Product></PricingEngines>""")
    _validate_engine(engine)
    engine.find("./Product/EngineParameters/Parameter").set("name", "TimeSteps")
    with pytest.raises(UnsupportedInputError, match="pricing engine"):
        _validate_engine(engine)


@pytest.mark.parametrize("setting", ["calendarAdjustment", "currencyConfiguration", "dividendDataFile"])
def test_unrepresented_market_override_is_not_ignored(tmp_path, setting):
    from ingot.adapters.report_inputs.market_risk_equity_ordinary import (
        price_market_risk_ordinary_equity_options,
    )

    entry = tmp_path / "ore.xml"
    entry.write_text(f'<ORE><Setup><Parameter name="{setting}">override.xml</Parameter></Setup></ORE>')
    with pytest.raises(UnsupportedInputError, match="unrepresented market overrides"):
        price_market_risk_ordinary_equity_options(entry)
