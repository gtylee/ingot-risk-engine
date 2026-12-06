from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _period


RAW = Path("/private/tmp/pythonore-e2dff507c/Examples/Input")
ASOF = date(2016, 2, 5)


def test_period_parser_preserves_single_week_units_and_composite_month_tenors():
    assert _period("1W").units() == ql.Weeks
    assert _period("1Y3M") == ql.Period(15, ql.Months)


def _build(curve_id, config, conventions):
    return build_ore_helper_curve(
        asof=ASOF, curve_id=curve_id, curve_config_file=config,
        conventions_file=conventions, market_file=RAW / "market_20160205.txt")


def test_resolves_renamed_curve_and_convention_ids_from_raw_ore_files(tmp_path):
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    config_root = ET.parse(RAW / "curveconfig.xml").getroot()
    eur1d = config_root.find("./YieldCurves/YieldCurve[CurveId='EUR1D']")
    assert eur1d is not None
    eur1d.find("./CurveId").text = "EUR-DISCOUNT-ALIAS"
    aliases = {"EUR-EONIA-CONVENTIONS": "OVERNIGHT-ALIAS",
               "EUR-OIS-CONVENTIONS": "SWAP-ALIAS"}
    for segment in eur1d.findall("./Segments/*"):
        convention = segment.find("./Conventions")
        convention.text = aliases[convention.text]
    config = tmp_path / "curves-renamed.xml"
    config.write_bytes(ET.tostring(config_root, encoding="utf-8", xml_declaration=True))

    convention_root = ET.parse(RAW / "conventions.xml").getroot()
    for node in convention_root.iter():
        identifier = node.find("./Id")
        if identifier is not None and identifier.text in aliases:
            identifier.text = aliases[identifier.text]
    conventions = tmp_path / "conventions-renamed.xml"
    conventions.write_bytes(ET.tostring(convention_root, encoding="utf-8", xml_declaration=True))

    result = _build("EUR-DISCOUNT-ALIAS", config, conventions)
    assert result.spec.curve_id == "EUR-DISCOUNT-ALIAS"
    assert result.spec.currency == "EUR"
    assert len(result.pillars) == 32
    assert max(abs(item.residual) for item in result.pillars) < 6e-12


def test_resolves_usd_currency_and_index_from_the_selected_raw_recipe():
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    result = _build("USD1D", RAW / "curveconfig.xml", RAW / "conventions.xml")
    assert result.spec.currency == "USD"
    assert {segment.ois.index_name for segment in result.spec.helper_segments
            if segment.ois is not None} == {"USD-FedFunds"}
    assert len(result.pillars) == 20
    assert max(abs(item.residual) for item in result.pillars) < 6e-12


def test_curve_with_fra_or_swap_segments_fails_closed_from_ore_config():
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    with pytest.raises(UnsupportedInputError):
        _build("EUR3M", RAW / "curveconfig.xml", RAW / "conventions.xml")
