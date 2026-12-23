from __future__ import annotations

import pytest

from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model


def _simulation_xml(*, include_ir_default: bool = True,
                   include_fx_default: bool = True) -> str:
    default_ir = '''
      <LGM ccy="DEFAULT"><Volatility><InitialValue>0.01,0.02</InitialValue></Volatility>
        <Reversion><InitialValue>0.03</InitialValue></Reversion></LGM>''' if include_ir_default else ""
    default_fx = '''
      <CrossCcyLGM foreignCcy="DEFAULT"><DomesticCcy>USD</DomesticCcy>
        <Sigma><InitialValue>0.12,0.14</InitialValue></Sigma></CrossCcyLGM>''' if include_fx_default else ""
    return f"""<Simulation>
      <Parameters><Discretization>Exact</Discretization><Grid>3,6M</Grid>
        <Calendar>USD,CAD,JPY</Calendar><Sequence>SobolBrownianBridge</Sequence>
        <Scenario>Simple</Scenario><Seed>7</Seed><Samples>16</Samples>
        <DayCounter>Actual/Actual (ISDA)</DayCounter></Parameters>
      <CrossAssetModel><DomesticCcy>USD</DomesticCcy>
        <Currencies><Currency>USD</Currency><Currency>CAD</Currency><Currency>JPY</Currency></Currencies>
        <BootstrapTolerance>0.0001</BootstrapTolerance><Measure>LGM</Measure>
        <Discretization>Exact</Discretization><SalvagingAlgorithm>None</SalvagingAlgorithm>
        <InterestRateModels>{default_ir}
          <LGM ccy="USD"><Volatility><InitialValue>0.02</InitialValue></Volatility>
            <Reversion><InitialValue>0.04</InitialValue></Reversion></LGM>
        </InterestRateModels>
        <ForeignExchangeModels>{default_fx}
          <CrossCcyLGM foreignCcy="CAD"><DomesticCcy>USD</DomesticCcy>
            <Sigma><InitialValue>0.2</InitialValue></Sigma></CrossCcyLGM>
        </ForeignExchangeModels>
        <InstantaneousCorrelations>
          <Correlation factor1="IR:USD" factor2="IR:CAD">0.1</Correlation>
        </InstantaneousCorrelations>
      </CrossAssetModel></Simulation>"""


def test_ore_order_and_complete_default_clone_are_explicit_for_non_eur_currencies():
    model = parse_ore_simulation_model(_simulation_xml()).cross_asset

    assert model.domestic_currency == "USD"
    assert model.currencies == ("USD", "CAD", "JPY")
    assert model.factor_order == (
        "IR:USD", "IR:CAD", "IR:JPY", "FX:CADUSD", "FX:JPYUSD")
    assert tuple(rate.currency for rate in model.rate_models) == model.currencies
    assert model.rate_models[1].cloned_from == "DEFAULT"
    assert model.rate_models[1].qualifier == "DEFAULT"
    assert model.rate_models[1].fields == model.rate_models[2].fields
    assert model.rate_models[0].fields != model.rate_models[1].fields
    assert tuple((fx.foreign_currency, fx.domestic_currency) for fx in model.fx_models) == (
        ("CAD", "USD"), ("JPY", "USD"))
    assert model.fx_models[1].cloned_from == "DEFAULT"
    assert model.fx_models[1].qualifier == "DEFAULT"
    assert model.fx_models[1].fields == (
        ("DomesticCcy", "USD"), ("Sigma/InitialValue", "0.12,0.14"))
    assert model.fx_models[1].fields != model.fx_models[0].fields
    assert model.correlation[0][1] == pytest.approx(0.1)


def test_ore_model_rejects_missing_ir_or_fx_default_instead_of_guessing():
    with pytest.raises(ValueError, match="missing for CAD and default"):
        parse_ore_simulation_model(_simulation_xml(include_ir_default=False))
    with pytest.raises(ValueError, match="missing for JPY and default"):
        parse_ore_simulation_model(_simulation_xml(include_fx_default=False))


def test_ore_fx_orientation_must_target_the_ordered_domestic_currency():
    source = _simulation_xml().replace(
        '<CrossCcyLGM foreignCcy="CAD"><DomesticCcy>USD</DomesticCcy>',
        '<CrossCcyLGM foreignCcy="CAD"><DomesticCcy>JPY</DomesticCcy>')
    with pytest.raises(ValueError, match="another domestic currency"):
        parse_ore_simulation_model(source)


def test_cross_asset_process_defaults_and_sobol_enum_validation():
    xml = _simulation_xml()
    absent = xml.replace("<Scenario>Simple</Scenario>", "")
    assert parse_ore_simulation_model(absent).process == parse_ore_simulation_model(xml).process
    with pytest.raises(ValueError, match="Ordering"):
        parse_ore_simulation_model(absent.replace("</Parameters>", "<Ordering/></Parameters>"))
