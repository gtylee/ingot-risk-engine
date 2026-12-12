"""Source overlays select named funding curves, never an unrelated market role."""
from datetime import date
from math import exp
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.report_inputs.exposure_linear_funding import resolve_funding_views
from ingot.errors import UnsupportedInputError
from ingot.scenario_identity import ScenarioIdentity


@pytest.fixture
def funding_source(tmp_path):
    asof = date(2024, 1, 2)
    end = date(2026, 1, 2)
    base_ref = "Yield/CAD/CAD_OIS"
    base = ql.FlatForward(ql.Date.from_date(asof), .03, ql.Actual365Fixed())
    market = tmp_path / "today.xml"
    market.write_text(f"""<TodaysMarket>
      <Configuration id="default"><YieldCurvesId>fallback</YieldCurvesId></Configuration>
      <Configuration id="pricing"><YieldCurvesId>pricing</YieldCurvesId></Configuration>
      <Configuration id="simulation"><YieldCurvesId>simulation</YieldCurvesId></Configuration>
      <YieldCurves id="default"><YieldCurve name="LEND">Yield/CAD/LITERAL_DECOY</YieldCurve></YieldCurves>
      <YieldCurves id="fallback"><YieldCurve name="LEND">Yield/CAD/FALLBACK_LEND</YieldCurve></YieldCurves>
      <YieldCurves id="pricing">
        <YieldCurve name="BORROW">Yield/CAD/PRICING_BORROW</YieldCurve>
        <YieldCurve name="LEND">Yield/CAD/PRICING_LEND</YieldCurve>
      </YieldCurves>
      <YieldCurves id="simulation"><YieldCurve name="BORROW">Yield/CAD/SIM_BORROW</YieldCurve></YieldCurves>
      <DiscountingCurves id="default"><DiscountingCurve currency="CAD">{base_ref}</DiscountingCurve></DiscountingCurves>
    </TodaysMarket>""")
    entry = ET.fromstring("""<ORE><Markets><Parameter name="pricing">pricing</Parameter>
        <Parameter name="simulation">simulation</Parameter></Markets></ORE>""")
    conventions = tmp_path / "conventions.xml"
    conventions.write_text("""<Conventions><Zero><Id>CAD-ZERO</Id><TenorBased>true</TenorBased>
        <DayCounter>A365</DayCounter></Zero></Conventions>""")
    curves = tmp_path / "curveconfig.xml"
    spreads = {"SIM_BORROW": .011, "FALLBACK_LEND": -.007}
    # The inactive alternatives have no curve definitions or quotes at all.
    # An erroneous pricing/decoy selection therefore cannot pass silently.
    curves.write_text("<CurveConfiguration><YieldCurves>" + "".join(f"""
      <YieldCurve><CurveId>{curve}</CurveId><Currency>CAD</Currency><Segments><ZeroSpread>
        <Type>Zero Spread</Type><Conventions>CAD-ZERO</Conventions><ReferenceCurve>CAD_OIS</ReferenceCurve>
        <Quotes><Quote>ZERO/YIELD_SPREAD/CAD/{curve}/A365/2Y</Quote>
          <Quote>ZERO/YIELD_SPREAD/CAD/{curve}/A365/5Y</Quote></Quotes>
      </ZeroSpread></Segments></YieldCurve>""" for curve in spreads) + "</YieldCurves></CurveConfiguration>")
    quotes = tmp_path / "quotes.txt"
    quotes.write_text("".join(f"20240102 ZERO/YIELD_SPREAD/CAD/{curve}/A365/{tenor} {spread}\n"
                              for curve, spread in spreads.items() for tenor in ("2Y", "5Y")))
    assembly = SimpleNamespace(
        asof=asof, roles={}, ccs_calibration_market=None, available_curves={base_ref: base},
        source_files={"curveConfigFile": curves, "conventionsFile": conventions, "marketDataFile": quotes},
        source_sha256={},
    )
    params = {"fvaBorrowingCurve": "BORROW"}
    identity = ScenarioIdentity("funding-role", "CAD", "CAD", "LGM", asof, "A365", (1,))

    def resolve(*, role="shared", pricing="pricing", lender="LEND"):
        entry.find("./Markets/Parameter[@name='pricing']").text = pricing
        assembly.roles = {key: SimpleNamespace(selector=selector)
                          for key, selector in resolve_market_roles(entry, market).items()}
        return resolve_funding_views(assembly, params={**params, "fvaLendingCurve": lender},
                                     identity=identity, dates=(asof, end), market_role=role)

    return resolve, market


def test_simulation_named_overlay_builds_funding_only_curve_and_selected_default(funding_source):
    resolve, _ = funding_source
    ois, borrow, lend = resolve(role="simulation")
    end = date(2026, 1, 2)
    dt = ois.time_from_date(end)
    assert ois.discount(dt) == pytest.approx(exp(-.03 * dt), abs=2e-15)
    assert borrow.discount(dt) == pytest.approx(exp(-.041 * dt), abs=2e-15)
    assert lend.discount(dt) == pytest.approx(exp(-.023 * dt), abs=2e-15)


def test_unverified_xva_routes_refuse_split_bindings_but_preserve_shared(funding_source):
    resolve, _ = funding_source
    with pytest.raises(UnsupportedInputError, match="split pricing/simulation funding bindings"):
        resolve()
    shared = resolve(pricing="simulation")
    ordinary = resolve(role="simulation")
    assert [curve.interpolation_knots for curve in shared] == [curve.interpolation_knots for curve in ordinary]


@pytest.mark.parametrize("fallback", (None, "Yield/USD/LEND", "Default/CAD/LEND"))
def test_missing_or_wrong_simulation_and_default_alias_never_uses_pricing(funding_source, fallback):
    resolve, market = funding_source
    tree = ET.parse(market)
    section = tree.find("./YieldCurves[@id='fallback']")
    named = section.find("YieldCurve")
    if fallback is None:
        section.remove(named)
    else:
        named.text = fallback
    tree.write(market)
    with pytest.raises(UnsupportedInputError, match="selected funding curve 'LEND'.*unavailable"):
        resolve(role="simulation")


def test_exact_forwarding_alias_is_refused_even_outside_native_index_grammar(funding_source):
    resolve, market = funding_source
    tree = ET.parse(market)
    indices = ET.SubElement(tree.getroot(), "IndexForwardingCurves", id="default")
    ET.SubElement(indices, "Index", name="LEND").text = "Yield/CAD/CAD_OIS"
    tree.write(market)
    with pytest.raises(UnsupportedInputError, match="funding alias 'LEND' overlaps ORE's index namespace"):
        resolve(role="simulation")


@pytest.mark.parametrize("alias", ("BANK_FUNDING_CAD", "CAD-FUNDING-5Y-LEND"))
def test_demonstrably_non_index_alias_keeps_the_genuine_funding_curve(funding_source, alias):
    resolve, market = funding_source
    original = resolve(role="simulation")[2]
    tree = ET.parse(market)
    selected = tree.find("./YieldCurves[@id='fallback']/YieldCurve")
    selected.set("name", alias)
    tree.write(market)
    selected_curve = resolve(role="simulation", lender=alias)[2]
    assert selected_curve.interpolation_knots == original.interpolation_knots
