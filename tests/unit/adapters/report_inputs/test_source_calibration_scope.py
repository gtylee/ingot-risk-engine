from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs import source_calibration_scope as scope_module
from ingot.adapters.report_inputs.source_calibration_scope import (
    build_pricing_scope_yield_evidence, resolve_pricing_calibration_scope,
)
from ingot.domain import Swap, SwapLeg


@pytest.fixture(autouse=True)
def _resolved_plain_swap(monkeypatch):
    start, end = date(2016, 2, 9), date(2036, 2, 9)
    trade = Swap("SWAP_EUR", "CPTY_A", "CPTY_A", (
        SwapLeg(True, "EUR", 1_000_000, "fixed", start, end, "1Y", "TARGET",
                "MF", "MF", "30/360", fixed_rate=0.01),
        SwapLeg(False, "EUR", 1_000_000, "float", start, end, "6M", "TARGET",
                "MF", "MF", "A360", index="EUR-EURIBOR-6M"),
    ))

    def resolve(path, *, root, **_kwargs):
        _, _, sources = scope_module._bound_sources(Path(path), Path(path).read_bytes())
        roles = scope_module.resolve_market_roles(root, sources["marketConfigFile"])
        return SimpleNamespace(portfolio=(trade,)), roles

    monkeypatch.setattr(scope_module, "resolve_pricing_request", resolve)


def _case(tmp_path: Path, *, curves_active: str = "N", calibration: str | None = "Y",
          extra_market: str = "", pricing_selector: str = "eur_swap_only") -> Path:
    input_dir = tmp_path / "Input"
    input_dir.mkdir(parents=True)
    market = input_dir / "todaysmarket.xml"
    market.write_text(f"""<TodaysMarket>
      <Configuration id="default">
        <DiscountingCurvesId>eur_selected</DiscountingCurvesId>
        <IndexForwardingCurvesId>eur_selected</IndexForwardingCurvesId>
      </Configuration>
      <DiscountingCurves id="eur_selected">
        <DiscountingCurve currency="EUR">Yield/EUR/EUR1D</DiscountingCurve>
      </DiscountingCurves>
      <IndexForwardingCurves id="eur_selected">
        <Index name="EUR-EURIBOR-3M">Yield/EUR/EUR3M</Index>
        <Index name="EUR-EURIBOR-6M">Yield/EUR/EUR6M</Index>
      </IndexForwardingCurves>
      {extra_market}
    </TodaysMarket>""")
    for name in ("market.txt", "fixings.txt", "curveconfig.xml", "conventions.xml"):
        (input_dir / name).write_text("public test input\n")
    entrypoint = input_dir / "ore.xml"
    calibration_param = ("" if calibration is None else
                         f'<Parameter name="outputTodaysMarketCalibration">{calibration}</Parameter>')
    entrypoint.write_text(f"""<ORE>
      <Setup>
        <Parameter name="asofDate">2016-02-05</Parameter>
        <Parameter name="inputPath">Input</Parameter>
        <Parameter name="marketDataFile">market.txt</Parameter>
        <Parameter name="fixingDataFile">fixings.txt</Parameter>
        <Parameter name="curveConfigFile">curveconfig.xml</Parameter>
        <Parameter name="conventionsFile">conventions.xml</Parameter>
        <Parameter name="marketConfigFile">todaysmarket.xml</Parameter>
      </Setup>
      <Markets><Parameter name="pricing">{pricing_selector}</Parameter></Markets>
      <Analytics>
        <Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic>
        <Analytic type="cashflow"><Parameter name="active">Y</Parameter></Analytic>
        <Analytic type="curves">
          <Parameter name="active">{curves_active}</Parameter>
          <Parameter name="configuration">unused_curves_selector</Parameter>
          <Parameter name="grid">240,1M</Parameter>
          {calibration_param}
        </Analytic>
      </Analytics>
    </ORE>""")
    return entrypoint


def test_inactive_curves_and_calibration_flag_are_independent(tmp_path):
    source = _case(tmp_path, curves_active="N", calibration="Y")
    scope = resolve_pricing_calibration_scope(source)
    assert scope.active_analytics == ("cashflow", "npv")
    assert not scope.curves_analytic_active
    assert scope.calibration_requested
    assert scope.curves_configuration == "unused_curves_selector"
    assert scope.pricing_selector == "eur_swap_only"
    assert tuple(item.reference for item in scope.selections) == (
        "Yield/EUR/EUR1D", "Yield/EUR/EUR6M",
    )
    assert scope.supported and not scope.blockers

    defaulted = resolve_pricing_calibration_scope(
        _case(tmp_path / "native-default", curves_active="N", calibration=None))
    assert not defaulted.curves_analytic_active
    assert defaulted.calibration_requested  # native CurvesRequest default is Y
    assert defaulted.supported

    source = _case(tmp_path / "disabled", curves_active="N", calibration="N")
    disabled = resolve_pricing_calibration_scope(source)
    assert not disabled.calibration_requested
    assert not disabled.supported
    assert disabled.blockers == ("today's-market calibration output is not requested",)


def test_explicit_named_pricing_configuration_keeps_only_consumed_yield_objects(tmp_path):
    source = _case(
        tmp_path, pricing_selector="pricing_alt",
        extra_market="""<Configuration id="pricing_alt">
          <DiscountingCurvesId>eur_selected</DiscountingCurvesId>
          <IndexForwardingCurvesId>eur_selected</IndexForwardingCurvesId>
        </Configuration>""",
    )
    scope = resolve_pricing_calibration_scope(source)
    assert scope.pricing_role.requested_configuration == "pricing_alt"
    assert scope.pricing_role.selected_configuration == "pricing_alt"
    assert tuple(item.reference for item in scope.selections) == (
        "Yield/EUR/EUR1D", "Yield/EUR/EUR6M",
    )
    assert all(item.reference != "Yield/EUR/EUR3M" for item in scope.selections)


def test_non_swap_calibration_scope_refuses_instead_of_guessing_curve_dependencies(tmp_path):
    source = _case(tmp_path)
    root = ET.parse(source).getroot()
    role = scope_module.resolve_market_roles(root, source.parent / "todaysmarket.xml")["pricing"]
    with pytest.raises(ValueError, match="plain Swap portfolios only"):
        scope_module._consumed_swap_yield_selections(role, (object(),))


def test_active_curves_is_not_mistaken_for_private_pricing_scope(tmp_path):
    source = _case(tmp_path, curves_active="Y", calibration="Y")
    scope = resolve_pricing_calibration_scope(source)
    assert scope.active_analytics == ("cashflow", "curves", "npv")
    assert scope.curves_analytic_active
    assert scope.calibration_requested
    assert not scope.supported
    assert "active analytics are outside the NPV plus cashflow scope" in scope.blockers
    assert "active curves output is outside the private calibration scope" in scope.blockers


def test_unrepresented_selected_market_family_fails_before_builder(tmp_path, monkeypatch):
    source = _case(tmp_path, extra_market="""<EquityVolatilities id="default">
      <EquityVolatility name="SPX">EquityVolatility/USD/SPX</EquityVolatility>
    </EquityVolatilities>""")
    scope = resolve_pricing_calibration_scope(source)
    assert "EquityVolatilities" in scope.unsupported_pricing_sections
    assert not scope.supported

    def unexpected_builder(*_args, **_kwargs):
        pytest.fail("unsupported scope must fail before constructing calibration evidence")

    monkeypatch.setattr(scope_module, "build_source_calibration_evidence", unexpected_builder)
    with pytest.raises(ValueError, match="unrepresented sections: EquityVolatilities"):
        build_pricing_scope_yield_evidence(scope)


def test_unselected_market_family_does_not_expand_pricing_scope(tmp_path):
    source = _case(tmp_path, extra_market="""<EquityVolatilities id="unused">
      <EquityVolatility name="SPX">EquityVolatility/USD/SPX</EquityVolatility>
    </EquityVolatilities>""")
    scope = resolve_pricing_calibration_scope(source)
    assert not scope.unsupported_families
    assert not scope.unsupported_pricing_sections
    assert scope.supported


def test_selected_unprojected_inflation_family_is_reported(tmp_path):
    source = _case(tmp_path, extra_market="""<ZeroInflationIndexCurves id="cpi">
      <ZeroInflationIndexCurve name="EUHICPXT">Inflation/EUHICPXT/EUHICPXT_ZC_Swaps</ZeroInflationIndexCurve>
    </ZeroInflationIndexCurves>""")
    market = source.parent / "todaysmarket.xml"
    text = market.read_text().replace(
        "<IndexForwardingCurvesId>eur_selected</IndexForwardingCurvesId>",
        "<IndexForwardingCurvesId>eur_selected</IndexForwardingCurvesId>"
        "<ZeroInflationIndexCurvesId>cpi</ZeroInflationIndexCurvesId>",
    )
    market.write_text(text)
    scope = resolve_pricing_calibration_scope(source)
    assert scope.unsupported_families == ("inflationCurve",)
    assert not scope.supported


def test_broad_active_sensitivity_is_not_inferred_from_trade_curve_roles(tmp_path):
    source = _case(tmp_path)
    text = source.read_text().replace(
        '<Analytic type="curves">',
        '<Analytic type="sensitivity"><Parameter name="active">Y</Parameter></Analytic>\n'
        '<Analytic type="curves">',
    )
    source.write_text(text)
    scope = resolve_pricing_calibration_scope(source)
    assert scope.active_analytics == ("cashflow", "npv", "sensitivity")
    assert not scope.supported
    assert "active analytics are outside the NPV plus cashflow scope" in scope.blockers
