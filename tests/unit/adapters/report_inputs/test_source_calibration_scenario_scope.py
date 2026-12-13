"""Strict nested native grammar rejects a preview pretending to cover unknown demand."""
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.source_calibration_scenario_scope import validate_native_scenario_market


_SCOPE = """<Market><BaseCurrency>CAD</BaseCurrency><Currencies><Currency>CAD</Currency></Currencies>
    <YieldCurves><Configuration><Tenors>1Y,2Y</Tenors><Interpolation>LogLinear</Interpolation>
    <Extrapolation>Y</Extrapolation></Configuration></YieldCurves>
    <DefaultCurves><Names/><Tenors>1Y,5Y</Tenors></DefaultCurves>
    <EquityVolatilities><Names><Name>STOCK</Name></Names><Simulate>N</Simulate>
    <ReactionToTimeDecay>ConstantVariance</ReactionToTimeDecay><Expiries>1Y</Expiries>
    </EquityVolatilities>
    <CapFloorVolatilities><Currencies><Currency>CAD</Currency></Currencies><Simulate>N</Simulate>
    <ReactionToTimeDecay>ConstantVariance</ReactionToTimeDecay><Expiries/><Strikes/>
    </CapFloorVolatilities></Market>"""


def _validate(market, *, default_credit_id="Default/CAD/CLIENT_CURVE"):
    def selector(credit_id):
        return SimpleNamespace(objects={
            "DiscountingCurves": SimpleNamespace(values={"CAD": "Yield/CAD/DISC"}),
            "IndexForwardingCurves": SimpleNamespace(values={}),
            "DefaultCurves": SimpleNamespace(values={"CLIENT": credit_id}, selected_id="case"),
        })
    simulation = SimpleNamespace(selector=selector("Default/CAD/CLIENT_CURVE"))
    assembly = SimpleNamespace(
        roles={"simulation": simulation}, available_curves={"Yield/CAD/DISC": object()},
        ccs_calibration_market=None,
        simulation_source=SimpleNamespace(factor_order=("IR:CAD",), curve_tenors=("1Y", "2Y")),
    )
    validate_native_scenario_market(market, assembly=assembly, default_role=selector(default_credit_id))


@pytest.mark.parametrize(("path", "text", "expected"), (
    ("EquityVolatilities", "<Unrepresented>Y</Unrepresented>", "unsupported nested"),
    ("EquityVolatilities", "<Simulate>Y</Simulate>", "duplicate native"),
    ("EquityVolatilities", "<Expiries name='STOCK.*'>2Y</Expiries>", "duplicate native"),
    ("EquityVolatilities", "<Surface><Moneyness name='STOCK.*'>1</Moneyness></Surface>", "literal"),
    ("EquityVolatilities", "<Surface><StandardDeviations>0</StandardDeviations>"
                          "<Moneyness>1</Moneyness></Surface>", "conflicting"),
    ("EquityVolatilities", "<Surface><Moneyness name='OTHER'>1</Moneyness></Surface>", "unselected"),
    ("EquityVolatilities", "<Surface><Moneyness name='STOCK'>1</Moneyness></Surface>", "outside canonical"),
    ("CapFloorVolatilities", "<UseCapAtm>unknown</UseCapAtm>", "UseCapAtm"),
    ("CapFloorVolatilities", "<UseCapAtm>Y</UseCapAtm>", "outside canonical"),
    ("CapFloorVolatilities", "<SmileDynamics key='CAD'>StickyStrike</SmileDynamics>", "unsupported nested"),
    ("DefaultCurves", "<SimulateRecoveryRates><Value>N</Value></SimulateRecoveryRates>", "malformed"),
    ("DefaultCurves/Names", "<Name>UNKNOWN_CPTY</Name>", "missing native survival/recovery"),
    ("DefaultCurves/Names", "<Name>CLIENT</Name>", "not covered by static XVA"),
))
def test_nested_scenario_modifiers_do_not_disappear(path, text, expected):
    doc = ET.fromstring(_SCOPE)
    doc.find(path).append(ET.fromstring(text))
    with pytest.raises(ValueError, match=expected):
        _validate(doc)


def test_explicit_default_booleans_and_empty_credit_names_are_supported():
    doc = ET.fromstring(_SCOPE)
    for parent, name, flag in (("DefaultCurves", "SimulateSurvivalProbabilities", "Y"),
                                ("DefaultCurves", "SimulateRecoveryRates", "N"),
                                ("CapFloorVolatilities", "AdjustOptionletPillars", "false"),
                                ("CapFloorVolatilities", "UseCapAtm", "N")):
        ET.SubElement(doc.find(parent), name).text = flag
    _validate(doc)


def test_credit_cannot_substitute_parent_role_default():
    doc = ET.fromstring(_SCOPE)
    ET.SubElement(doc.find("DefaultCurves/Names"), "Name").text = "CLIENT"
    with pytest.raises(ValueError, match="non-default source"):
        _validate(doc, default_credit_id="Default/CAD/OTHER_CURVE")
