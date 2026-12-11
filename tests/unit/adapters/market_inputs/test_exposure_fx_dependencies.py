from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.market_inputs.exposure_fx_dependencies import (
    selected_fx_smile_curve_references,
)
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssemblyError


def _role(mapping):
    return SimpleNamespace(objects={
        "FxVolatilities": SimpleNamespace(values=mapping),
    })


def test_selected_smile_dependencies_follow_pricing_mapping_orientation():
    config = ET.fromstring("""
      <CurveConfiguration><YieldCurves>
        <YieldCurve><CurveId>USD-SOFR</CurveId><Currency>USD</Currency></YieldCurve>
        <YieldCurve><CurveId>JPY-IN-USD</CurveId><Currency>JPY</Currency></YieldCurve>
        <YieldCurve><CurveId>EUR-IN-USD</CurveId><Currency>EUR</Currency></YieldCurve>
      </YieldCurves><FXVolatilities>
        <FXVolatility><CurveId>USDJPYVOL</CurveId><Dimension>Smile</Dimension>
          <FXForeignCurveID>Yield/USD/USD-SOFR</FXForeignCurveID>
          <FXDomesticCurveID>Yield/JPY/JPY-IN-USD</FXDomesticCurveID>
        </FXVolatility>
        <FXVolatility><CurveId>EURUSDATM</CurveId><Dimension>ATM</Dimension>
          <FXForeignCurveID>Yield/EUR/EUR-IN-USD</FXForeignCurveID>
          <FXDomesticCurveID>Yield/USD/USD-SOFR</FXDomesticCurveID>
        </FXVolatility>
      </FXVolatilities></CurveConfiguration>
    """)

    refs = selected_fx_smile_curve_references(
        config, _role({"USDJPY": "FXVolatility/USD/JPY/USDJPYVOL",
                       "EURUSD": "FXVolatility/EUR/USD/EURUSDATM"}), {"JPYUSD"})

    assert refs == {"Yield/USD/USD-SOFR", "Yield/JPY/JPY-IN-USD"}


def test_unmapped_pair_does_not_add_unselected_smile_curves():
    config = ET.fromstring("""
      <CurveConfiguration><YieldCurves>
        <YieldCurve><CurveId>EUR-IN-USD</CurveId><Currency>EUR</Currency></YieldCurve>
        <YieldCurve><CurveId>USD-SOFR</CurveId><Currency>USD</Currency></YieldCurve>
      </YieldCurves><FXVolatilities>
        <FXVolatility><CurveId>EURUSDVOL</CurveId><Dimension>Smile</Dimension>
          <FXForeignCurveID>Yield/EUR/EUR-IN-USD</FXForeignCurveID>
          <FXDomesticCurveID>Yield/USD/USD-SOFR</FXDomesticCurveID>
        </FXVolatility>
      </FXVolatilities></CurveConfiguration>
    """)

    assert selected_fx_smile_curve_references(config, _role({}), {"EURUSD"}) == frozenset()


@pytest.mark.parametrize("definition", [
    "<FXVolatility><CurveId>EURUSDVOL</CurveId><Dimension>Smile</Dimension></FXVolatility>",
    "<FXVolatility><CurveId>EURUSDVOL</CurveId><Dimension>Smile</Dimension>"
    "<FXForeignCurveID>Yield/EUR/EUR</FXForeignCurveID>"
    "<FXDomesticCurveID>Yield/EUR/EUR</FXDomesticCurveID></FXVolatility>",
])
def test_selected_smile_rejects_missing_or_identical_curve_dependencies(definition):
    config = ET.fromstring(f"<CurveConfiguration><FXVolatilities>{definition}</FXVolatilities></CurveConfiguration>")

    with pytest.raises(ExposureMarketAssemblyError):
        selected_fx_smile_curve_references(
            config, _role({"EURUSD": "FXVolatility/EUR/USD/EURUSDVOL"}), {"EURUSD"})
