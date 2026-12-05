"""Only curves in the selected TodayMarket dependency graph require quotes."""
from pathlib import Path
from shutil import copytree
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_input import UnsupportedInputError, read_request
from ingot.market import build_market, load_market_snapshot


FIXTURE = Path(__file__).parents[1] / "fixtures/minimal_eur_swap/Input"


def _copy(tmp_path: Path) -> Path:
    target = tmp_path / "Input"
    copytree(FIXTURE, target)
    return target / "ore.xml"


def _add_curve(file: Path, curve_id: str, quote: str) -> None:
    tree = ET.parse(file)
    parent = tree.getroot().find("YieldCurves")
    curve = ET.SubElement(parent, "YieldCurve")
    ET.SubElement(curve, "CurveId").text = curve_id
    segments = ET.SubElement(curve, "Segments")
    direct = ET.SubElement(segments, "Direct")
    ET.SubElement(ET.SubElement(direct, "Quotes"), "Quote").text = quote
    tree.write(file)


def test_unselected_curve_quote_is_not_validated_or_built(tmp_path):
    original = read_request(FIXTURE / "ore.xml")
    expected = load_market_snapshot(original)
    ore = _copy(tmp_path)
    _add_curve(ore.parent / "curveconfig.xml", "UNUSED", "ZERO/RATE/EUR/UNUSED/A360/99Y")
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    assert snapshot.curve_quotes == expected.curve_quotes
    assert "UNUSED" not in snapshot.curve_quotes
    market = build_market(request, snapshot)
    assert set(market.discount_curves) == set(expected.currency_discount_curves)


def test_selected_curve_missing_quote_fails_closed(tmp_path):
    ore = _copy(tmp_path)
    config = ore.parent / "curveconfig.xml"
    tree = ET.parse(config)
    selected = next(node for node in tree.getroot().find("YieldCurves") if node.findtext("CurveId") == "EUR1D")
    ET.SubElement(selected.find("./Segments/Direct/Quotes"), "Quote").text = "ZERO/RATE/EUR/EUR1D/A360/99Y"
    tree.write(config)
    with pytest.raises(ValueError, match="missing raw quote .*99Y.* required by curve EUR1D"):
        load_market_snapshot(read_request(ore))


def test_selected_curve_definition_and_quote_identifier_are_required(tmp_path):
    ore = _copy(tmp_path)
    config = ore.parent / "curveconfig.xml"
    tree = ET.parse(config)
    selected = next(node for node in tree.getroot().find("YieldCurves") if node.findtext("CurveId") == "EUR1D")
    selected.find("CurveId").text = "RENAMED"
    tree.write(config)
    with pytest.raises(UnsupportedInputError, match="selected yield curve definition.*EUR1D"):
        load_market_snapshot(read_request(ore))
