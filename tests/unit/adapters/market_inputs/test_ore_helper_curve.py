
from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _period


RAW = PYTHONORE_ROOT / 'Examples/Input'
ASOF = date(2016, 2, 5)


def test_period_parser_preserves_single_week_units_and_composite_month_tenors():
    assert _period("1W").units() == ql.Weeks
    assert _period("1Y3M") == ql.Period(15, ql.Months)


def _build(curve_id, config, conventions, market=RAW / "market_20160205.txt",
           dependencies=None):
    return build_ore_helper_curve(
        asof=ASOF, curve_id=curve_id, curve_config_file=config,
        conventions_file=conventions, market_file=market,
        dependency_curves=dependencies)


def test_resolves_renamed_curve_and_convention_ids_from_raw_ore_files(tmp_path):
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    config_root = ET.parse(RAW / "curveconfig.xml").getroot()
    eur1d = config_root.find("./YieldCurves/YieldCurve[CurveId='EUR1D']")
    assert eur1d is not None
    eur1d.find("./CurveId").text = "EUR-DISCOUNT-ALIAS"
    eur1d.find("./DiscountCurve").text = "EUR-DISCOUNT-ALIAS"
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


def test_selected_ois_helper_accepts_explicit_overnight_index_override():
    """ORE OvernightIndex declarations are valid selected OIS dependencies."""
    from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import _ois_helper

    raw = Path(__file__).resolve().parents[4] / "tests/fixtures/ten_currency_curves/Input"
    curve_config = ET.parse(raw / "curveconfig.xml").getroot()
    conventions = ET.parse(raw / "conventions.xml").getroot()
    curve = next(node for node in curve_config.findall("./YieldCurves/YieldCurve")
                 if node.findtext("./Currency") == "CAD"
                 and node.findtext("./CurveId") == "discount-CAD")
    segment = next(node for node in curve.findall("./Segments/*")
                   if node.findtext("./Type") == "OIS")
    convention = next(node for node in conventions.findall("./OIS")
                      if node.findtext("./Id") == segment.findtext("./Conventions"))
    index_id = convention.findtext("./Index")
    override = ET.SubElement(conventions, "OvernightIndex")
    for name, value in (("Id", index_id), ("DayCounter", "ACT/365F"),
                        ("FixingCalendar", "Canada"), ("SettlementDays", "0")):
        ET.SubElement(override, name).text = value
    quote = segment.findtext("./Quotes/Quote")
    assert quote
    helper = _ois_helper(
        segment, conventions, quote, 0.02, asof=date(2020, 2, 10),
        curve_id="discount-CAD", currency="CAD", discount_id="discount-CAD",
        available_curves={},
    )
    assert helper.pillarDate() > ql.Date(10, 2, 2020)


def test_resolves_renamed_term_curve_and_discount_dependency(tmp_path):
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    config_root = ET.parse(RAW / "curveconfig.xml").getroot()
    discount = config_root.find("./YieldCurves/YieldCurve[CurveId='EUR1D']")
    projection = config_root.find("./YieldCurves/YieldCurve[CurveId='EUR3M']")
    assert discount is not None and projection is not None
    discount.find("./CurveId").text = "EUR-DISCOUNT-ALIAS"
    discount.find("./DiscountCurve").text = "EUR-DISCOUNT-ALIAS"
    projection.find("./CurveId").text = "EUR-PROJECTION-ALIAS"
    projection.find("./DiscountCurve").text = "EUR-DISCOUNT-ALIAS"
    for segment in discount.findall("./Segments/*"):
        reference = segment.find("./ProjectionCurve")
        if reference is not None and reference.text == "EUR1D":
            reference.text = "EUR-DISCOUNT-ALIAS"
    for segment in projection.findall("./Segments/*"):
        reference = segment.find("./ProjectionCurve")
        if reference is not None and reference.text == "EUR3M":
            reference.text = "EUR-PROJECTION-ALIAS"
    aliases = {
        "EUR-EONIA-CONVENTIONS": "ON-ALIAS",
        "EUR-OIS-CONVENTIONS": "OIS-ALIAS",
        "EUR-EURIBOR-CONVENTIONS": "DEPOSIT-ALIAS",
        "EUR-3M-FRA-CONVENTIONS": "FRA-ALIAS",
        "EUR-3M-SWAP-CONVENTIONS": "SWAP-ALIAS",
    }
    for curve in (discount, projection):
        for segment in curve.findall("./Segments/*"):
            reference = segment.find("./Conventions")
            reference.text = aliases[reference.text]
    config = tmp_path / "term-curves-renamed.xml"
    config.write_bytes(ET.tostring(config_root, encoding="utf-8", xml_declaration=True))
    convention_root = ET.parse(RAW / "conventions.xml").getroot()
    for node in convention_root.iter():
        identifier = node.find("./Id")
        if identifier is not None and identifier.text in aliases:
            identifier.text = aliases[identifier.text]
    conventions = tmp_path / "term-conventions-renamed.xml"
    conventions.write_bytes(ET.tostring(convention_root, encoding="utf-8", xml_declaration=True))

    overnight = _build("EUR-DISCOUNT-ALIAS", config, conventions)
    term = _build("EUR-PROJECTION-ALIAS", config, conventions,
                  dependencies={"EUR-DISCOUNT-ALIAS": overnight.curve})
    assert term.spec.curve_id == "EUR-PROJECTION-ALIAS"
    assert term.spec.discount_curve_id == "EUR-DISCOUNT-ALIAS"
    assert term.spec.currency == "EUR"
    assert {segment.segment_type for segment in term.spec.helper_segments} == {
        "Deposit", "FRA", "Swap"}
    assert {segment.convention_id for segment in term.spec.helper_segments} == {
        "DEPOSIT-ALIAS", "FRA-ALIAS", "SWAP-ALIAS"}
    assert len(term.pillars) == 27
    assert max(abs(item.residual) for item in term.pillars) < 2e-12


def test_resolves_usd_term_curve_and_uses_mutated_market_quote(tmp_path):
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    config_root = ET.parse(RAW / "curveconfig.xml").getroot()
    projection = config_root.find("./YieldCurves/YieldCurve[CurveId='USD3M']")
    assert projection is not None
    projection.find("./CurveId").text = "USD-TERM-ALIAS"
    for reference in projection.findall("./Segments/*/ProjectionCurve"):
        if reference.text == "USD3M":
            reference.text = "USD-TERM-ALIAS"
    config = tmp_path / "usd-term-renamed.xml"
    config.write_bytes(ET.tostring(config_root, encoding="utf-8", xml_declaration=True))
    overnight = _build("USD1D", RAW / "curveconfig.xml", RAW / "conventions.xml")
    original = _build("USD-TERM-ALIAS", config, RAW / "conventions.xml",
                      dependencies={"USD1D": overnight.curve})
    source = (RAW / "market_20160205.txt").read_bytes()
    source = source.replace(b"20160205 IR_SWAP/RATE/USD/2D/3M/2Y 0.009268",
                            b"20160205 IR_SWAP/RATE/USD/2D/3M/2Y 0.009278")
    changed_market = tmp_path / "market-mutated.txt"
    changed_market.write_bytes(source)
    changed = _build("USD-TERM-ALIAS", config, RAW / "conventions.xml",
                     market=changed_market, dependencies={"USD1D": overnight.curve})
    assert changed.spec.curve_id == "USD-TERM-ALIAS"
    assert changed.spec.currency == "USD"
    assert changed.spec.discount_curve_id == "USD1D"
    assert len(changed.pillars) == 22
    assert max(abs(item.residual) for item in changed.pillars) < 2e-12
    assert changed.pillars[-1].quote == original.pillars[-1].quote
    quote = next(item for item in changed.pillars
                 if item.quote_key == "IR_SWAP/RATE/USD/2D/3M/2Y")
    original_curve_value = original.curve.discount(ql.Date(9, 2, 2018))
    changed_curve_value = changed.curve.discount(ql.Date(9, 2, 2018))
    assert quote.quote == pytest.approx(0.009278, abs=0.0)
    assert abs(changed_curve_value - original_curve_value) > 1e-8


def test_term_curve_requires_its_selected_discount_dependency():
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    with pytest.raises(UnsupportedInputError, match="requires dependency curve 'EUR1D'"):
        _build("EUR3M", RAW / "curveconfig.xml", RAW / "conventions.xml")


def test_term_segment_projection_reference_is_resolved_not_ignored(tmp_path):
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    config_root = ET.parse(RAW / "curveconfig.xml").getroot()
    projection = config_root.find("./YieldCurves/YieldCurve[CurveId='EUR3M']")
    assert projection is not None
    projection.find("./Segments/Simple/ProjectionCurve").text = "EUR1D"
    config = tmp_path / "wrong-projection.xml"
    config.write_bytes(ET.tostring(config_root, encoding="utf-8", xml_declaration=True))
    overnight = _build("EUR1D", RAW / "curveconfig.xml", RAW / "conventions.xml")
    with pytest.raises(UnsupportedInputError, match="references unsupported projection curve 'EUR1D'"):
        _build("EUR3M", config, RAW / "conventions.xml",
               dependencies={"EUR1D": overnight.curve})


def test_basis_quote_index_tenors_must_match_resolved_pay_receive_convention(tmp_path):
    if not all((RAW / name).is_file() for name in (
            "curveconfig.xml", "conventions.xml", "market_20160205.txt")):
        pytest.skip("pinned raw ORE market files unavailable")
    config_root = ET.parse(RAW / "curveconfig.xml").getroot()
    curve = config_root.find("./YieldCurves/YieldCurve[CurveId='USD6M']")
    assert curve is not None
    quote = curve.find("./Segments/TenorBasis/Quotes/Quote")
    assert quote is not None
    quote.text = quote.text.replace("/3M/6M/USD/", "/1M/6M/USD/")
    config = tmp_path / "wrong-basis-tenor.xml"
    config.write_bytes(ET.tostring(config_root, encoding="utf-8", xml_declaration=True))
    from ingot.adapters.ore_curve_inputs import resolve_curve_specs
    from types import SimpleNamespace
    with pytest.raises(UnsupportedInputError, match="leg tenors disagree"):
        resolve_curve_specs(SimpleNamespace(
            curve_config_file=config, conventions_file=RAW / "conventions.xml"), {"USD6M"})
