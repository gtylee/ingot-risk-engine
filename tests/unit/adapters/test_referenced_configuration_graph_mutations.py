"""Focused graph controls for selected MinimalSetup configuration references.

These are parser/dispatch observations. Native ORE execution is covered only
by the separately gated native lanes and is not inferred here.
"""
from xml.etree import ElementTree as ET

from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability
from tests.unit.adapters.test_minimal_setup_compat_cli import _relocated_case


def _dispatch(case, input_dir):
    return dispatch_ore_capability(input_dir / "ore.xml", working_directory=case)


def test_selected_curve_reference_mutation_is_consumed(tmp_path):
    case, input_dir = _relocated_case(tmp_path)
    baseline = _dispatch(case, input_dir)
    assert baseline.status is EngineCapabilityStatus.RESOLVED

    market_path = input_dir / "todaysmarket.xml"
    tree = ET.parse(market_path)
    selected = tree.find("./DiscountingCurves[@id='default']/DiscountingCurve[@currency='EUR']")
    assert selected is not None
    selected.text = "Yield/EUR/EUR6M"
    tree.write(market_path, encoding="utf-8", xml_declaration=True)
    changed = _dispatch(case, input_dir)
    assert changed.status is EngineCapabilityStatus.RESOLVED
    assert changed.request.resolved_market_signature != baseline.request.resolved_market_signature


def test_missing_engine_reference_fails_and_unrelated_input_is_ignored(tmp_path):
    case, input_dir = _relocated_case(tmp_path)
    (input_dir / "unrelated.xml").write_text("<Unrelated><Value>changed</Value></Unrelated>")
    baseline = _dispatch(case, input_dir)
    assert baseline.status is EngineCapabilityStatus.RESOLVED

    # The configured trade-engine file is a shared file above Input/.
    engine = case.parent / "Input" / "pricingengine.xml"
    tree = ET.parse(engine)
    node = tree.find("./Product[@type='Swap']/Engine")
    assert node is not None
    node.text = "MISSING_ENGINE_ID"
    tree.write(engine, encoding="utf-8", xml_declaration=True)
    changed = _dispatch(case, input_dir)
    assert changed.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert "unsupported Swap pricing engine" in changed.error
