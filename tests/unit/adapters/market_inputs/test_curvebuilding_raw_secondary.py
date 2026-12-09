
from tests.fixtures.test_source_roots import NATIVE_ROOT
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import CurveBuildingRawError
from ingot.adapters.market_inputs.curvebuilding_raw_secondary_config import bma_definition
from ingot.adapters.market_inputs.curvebuilding_raw_secondary import (
    CurveBuildingSecondarySources,
    build_curvebuilding_secondary_curves,
)
from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure


EXAMPLES = NATIVE_ROOT / 'Examples/Input'
ASOF = date(2016, 2, 5)


def _require_sources():
    required = (
        EXAMPLES / "curveconfig.xml",
        EXAMPLES / "conventions.xml",
        EXAMPLES / "market_20160205.txt",
        EXAMPLES / "fixings_20160205.txt",
    )
    if not all(path.is_file() for path in required):
        pytest.skip("pinned raw ORE source checkout is unavailable")


def _dependencies():
    config = EXAMPLES / "curveconfig.xml"
    conventions = EXAMPLES / "conventions.xml"
    market = EXAMPLES / "market_20160205.txt"
    eur = build_exposure_eur_closure(ExposureEurSources(config, conventions, market, ASOF))
    usd = build_exposure_usd_closure(ExposureUsdSources(config, conventions, market, ASOF))
    return {"EUR1D": eur.eur1d, "USD3M": usd.usd3m}


def _sources(*, config=None, market=None, fixings=None, use_fixings=True):
    return CurveBuildingSecondarySources(
        config or EXAMPLES / "curveconfig.xml",
        EXAMPLES / "conventions.xml",
        market or EXAMPLES / "market_20160205.txt",
        fixings if fixings is not None else (EXAMPLES / "fixings_20160205.txt" if use_fixings else None),
        ASOF,
    )


def test_raw_zero_spread_and_municipal_ratio_curves_reprice_configured_quotes():
    _require_sources()
    dependencies = _dependencies()
    closure = build_curvebuilding_secondary_curves(
        _sources(),
        ("BENCHMARK_EUR", "BANK_EUR_BORROW", "BANK_EUR_LEND", "USDBMA"),
        dependencies,
    )
    curves = closure.curves
    assert closure.ore_source_commit == "bf423b2bfe863914618ff8062a28c58038a0d0ab"
    assert set(curves) == {
        "BENCHMARK_EUR",
        "BANK_EUR_BORROW",
        "BANK_EUR_LEND",
        "USDBMA",
    }
    assert len(closure.zero_spread_quotes) == 10
    assert len(closure.bma_pillars) == 16
    assert max(abs(pillar.residual) for pillar in closure.bma_pillars) < 1e-8
    assert all(pillar.quote == pytest.approx(0.8) for pillar in closure.bma_pillars)
    bma_nodes = dict(closure.bootstrapped_curve_nodes)["USDBMA"]
    by_date = dict(bma_nodes)
    # Rounded native ORE calibration pillars from the pinned original raw input.
    for node_date, native_discount in (
        (date(2016, 5, 12), 0.99866336),
        (date(2026, 2, 12), 0.87309500),
        (date(2036, 2, 14), 0.71306928),
        (date(2046, 2, 15), 0.58537740),
    ):
        assert by_date[node_date] == pytest.approx(native_discount, abs=5e-9)
    assert dict(closure.source_sha256).keys() == {
        "curveConfigFile",
        "conventionsFile",
        "marketDataFile",
        "fixingsFile",
    }
    references = {"BENCHMARK_EUR": "EUR1D", "BANK_EUR_BORROW": "EUR1D", "BANK_EUR_LEND": "EUR1D"}
    for quote in closure.zero_spread_quotes:
        curve = curves[quote.curve_id]
        reference = dependencies[references[quote.curve_id]]
        maturity = ql.Date.from_date(quote.maturity)
        expected = reference.zeroRate(
            maturity, ql.Actual365Fixed(), ql.Continuous
        ).rate() + quote.spread
        actual = curve.zeroRate(maturity, ql.Actual365Fixed(), ql.Continuous).rate()
        assert actual == pytest.approx(expected, abs=1e-11)


def test_bma_quote_term_selects_bma_schedule_period_not_projection_index_tenor():
    curve = ET.fromstring(
        """<YieldCurve><Currency>USD</Currency><DiscountCurve>USD3M</DiscountCurve>
        <Segments><Simple><Type>BMA Basis Swap</Type><Conventions>BMA</Conventions>
        <ProjectionCurve>USD3M</ProjectionCurve><Quotes>
        <Quote>BMA_SWAP/RATIO/USD/6M/1Y</Quote>
        </Quotes></Simple></Segments></YieldCurve>"""
    )
    conventions = ET.fromstring(
        """<Conventions><BMABasisSwap><Id>BMA</Id><Index>USD-LIBOR-3M</Index>
        <BMAIndex>USD-SIFMA</BMAIndex></BMABasisSwap></Conventions>"""
    )
    key = "BMA_SWAP/RATIO/USD/6M/1Y"
    definition, *_ = bma_definition("CUSTOM_BMA", curve, conventions, {key: 0.8})
    assert definition["index_period"] == "3M"
    assert definition["quotes"][0]["bma_period"] == "6M"


def test_raw_config_selects_quote_nodes_and_resolves_dependencies(tmp_path):
    _require_sources()
    root = ET.parse(EXAMPLES / "curveconfig.xml")
    source = root.find("./YieldCurves/YieldCurve[CurveId='BANK_EUR_BORROW']")
    assert source is not None
    source.find("CurveId").text = "CUSTOM_FUNDING"
    config = tmp_path / "curveconfig.xml"
    root.write(config, encoding="utf-8", xml_declaration=True)
    closure = build_curvebuilding_secondary_curves(
        _sources(config=config),
        ("CUSTOM_FUNDING",),
        {"EUR1D": _dependencies()["EUR1D"]},
    )
    assert closure.curve_ids == ("CUSTOM_FUNDING",)
    assert len(closure.zero_spread_quotes) == 4
    assert closure.zero_spread_quotes[0].curve_id == "CUSTOM_FUNDING"


def test_secondary_curves_fail_closed_for_missing_dependencies_fixings_and_quotes(tmp_path):
    _require_sources()
    with pytest.raises(CurveBuildingRawError, match="reference curve EUR1D was not supplied"):
        build_curvebuilding_secondary_curves(
            _sources(),
            ("BENCHMARK_EUR",),
            {"USD3M": _dependencies()["USD3M"]},
        )

    with pytest.raises(CurveBuildingRawError, match="raw fixing source"):
        build_curvebuilding_secondary_curves(
            _sources(use_fixings=False),
            ("USDBMA",),
            {"USD3M": _dependencies()["USD3M"]},
        )

    missing = tmp_path / "market.txt"
    rows = (EXAMPLES / "market_20160205.txt").read_text().splitlines()
    missing.write_text("\n".join(row for row in rows if "ZERO/YIELD_SPREAD/EUR/BENCHMARK_EUR/A365/5Y" not in row) + "\n")
    with pytest.raises(CurveBuildingRawError, match="quote set is incomplete"):
        build_curvebuilding_secondary_curves(
            _sources(market=missing),
            ("BENCHMARK_EUR",),
            {"EUR1D": _dependencies()["EUR1D"]},
        )


def test_zero_spread_xml_order_does_not_change_quote_maturity_pairing(tmp_path):
    _require_sources()
    root = ET.parse(EXAMPLES / "curveconfig.xml")
    node = root.find("./YieldCurves/YieldCurve[CurveId='BANK_EUR_BORROW']")
    assert node is not None
    quotes = node.findall("./Segments/ZeroSpread/Quotes/Quote")
    parent = node.find("./Segments/ZeroSpread/Quotes")
    assert parent is not None
    for quote in quotes:
        parent.remove(quote)
    for quote in reversed(quotes):
        parent.append(quote)
    config = tmp_path / "shuffled.xml"
    root.write(config, encoding="utf-8", xml_declaration=True)
    dependencies = _dependencies()
    ordered = build_curvebuilding_secondary_curves(
        _sources(), ("BANK_EUR_BORROW",), {"EUR1D": dependencies["EUR1D"]}
    )
    shuffled = build_curvebuilding_secondary_curves(
        _sources(config=config),
        ("BANK_EUR_BORROW",),
        {"EUR1D": dependencies["EUR1D"]},
    )
    assert ordered.zero_spread_quotes == shuffled.zero_spread_quotes
    for year in (2018, 2021, 2026, 2031, 2036):
        sample = ql.Date(5, ql.February, year)
        assert ordered.curves["BANK_EUR_BORROW"].discount(sample, True) == pytest.approx(
            shuffled.curves["BANK_EUR_BORROW"].discount(sample, True), abs=1e-14
        )


def test_configured_zero_spread_support_is_not_bound_to_eur_or_example_ids(tmp_path):
    asof = date(2016, 2, 5)
    config = tmp_path / "curveconfig.xml"
    config.write_text(
        """<CurveConfiguration><YieldCurves><YieldCurve>
        <CurveId>GBP_CUSTOM_FUNDING</CurveId><Currency>GBP</Currency><DiscountCurve/>
        <Segments><ZeroSpread><Type>Zero Spread</Type><Quotes>
        <Quote>ZERO/YIELD_SPREAD/GBP/SOURCE_LABEL/A365/1Y</Quote>
        <Quote>ZERO/YIELD_SPREAD/GBP/SOURCE_LABEL/A365/3Y</Quote>
        </Quotes><Conventions>GBP-ZERO</Conventions><ReferenceCurve>GBP-OIS</ReferenceCurve>
        </ZeroSpread></Segments></YieldCurve></YieldCurves></CurveConfiguration>"""
    )
    conventions = tmp_path / "conventions.xml"
    conventions.write_text(
        """<Conventions><Zero><Id>GBP-ZERO</Id><TenorBased>true</TenorBased>
        <DayCounter>A365</DayCounter><Compounding>Continuous</Compounding>
        <CompoundingFrequency>Daily</CompoundingFrequency></Zero></Conventions>"""
    )
    market = tmp_path / "market.txt"
    market.write_text(
        "20160205 ZERO/YIELD_SPREAD/GBP/SOURCE_LABEL/A365/1Y 0.001\n"
        "20160205 ZERO/YIELD_SPREAD/GBP/SOURCE_LABEL/A365/3Y -0.002\n"
    )
    asof_ql = ql.Date.from_date(asof)
    from ingot.market_builders.curve_nodes import DiscountCurveNodes
    base = DiscountCurveNodes.from_quantlib(
        [asof_ql, ql.Date(5, ql.February, 2021)], [1.0, 0.84]
    ).to_quantlib(ql.Actual365Fixed(), extrapolate=False)
    closure = build_curvebuilding_secondary_curves(
        CurveBuildingSecondarySources(config, conventions, market, asof=asof),
        ("GBP_CUSTOM_FUNDING",),
        {"GBP-OIS": base},
    )
    assert closure.curve_ids == ("GBP_CUSTOM_FUNDING",)
    assert tuple(quote.spread for quote in closure.zero_spread_quotes) == (0.001, -0.002)
    assert set(closure.curves) == {"GBP_CUSTOM_FUNDING"}


def test_secondary_worker_preserves_mixed_source_clock_and_range_policy(tmp_path):
    """Zero spread exposes numeric clock loss even with identical dated nodes."""
    config = tmp_path / "curveconfig.xml"
    config.write_text("""<CurveConfiguration><YieldCurves>
      <YieldCurve><CurveId>FUNDING</CurveId><Currency>GBP</Currency>
      <DiscountCurve/><Segments><ZeroSpread><Type>Zero Spread</Type><Quotes>
      <Quote>ZERO/YIELD_SPREAD/GBP/LABEL/A365/1Y</Quote>
      <Quote>ZERO/YIELD_SPREAD/GBP/LABEL/A365/3Y</Quote>
      </Quotes><Conventions>ZERO</Conventions><ReferenceCurve>REF</ReferenceCurve>
      </ZeroSpread></Segments></YieldCurve></YieldCurves></CurveConfiguration>""")
    conventions = tmp_path / "conventions.xml"
    conventions.write_text("""<Conventions><Zero><Id>ZERO</Id><TenorBased>true</TenorBased>
      <DayCounter>A365</DayCounter><Compounding>Continuous</Compounding>
      <CompoundingFrequency>Daily</CompoundingFrequency></Zero></Conventions>""")
    market = tmp_path / "market.txt"
    market.write_text("20160205 ZERO/YIELD_SPREAD/GBP/LABEL/A365/1Y 0.001\n"
                      "20160205 ZERO/YIELD_SPREAD/GBP/LABEL/A365/3Y -0.002\n")
    anchor = ql.Date.from_date(ASOF)
    from ingot.market_builders.curve_nodes import DiscountCurveNodes
    reference = DiscountCurveNodes.from_quantlib(
        [anchor, anchor+367, anchor+811, anchor+1825],
        [1.0, .98, .94, .8]).to_quantlib(ql.Actual360(), extrapolate=False)
    sources = CurveBuildingSecondarySources(config, conventions, market, asof=ASOF)
    closure = build_curvebuilding_secondary_curves(sources, ("FUNDING",), {"REF": reference})
    dep, = closure.dependencies
    assert dep.curve_id == "REF"
    assert dep.day_counter_name == "Actual/360"
    assert not dep.extrapolate
    reconstructed = dep.to_quantlib()
    assert reconstructed.times() == reference.times()
    assert reconstructed.discounts() == reference.discounts()
    with pytest.raises(RuntimeError):
        reconstructed.discount(anchor+2000)
    result = closure.curves["FUNDING"]
    independent = ql.PiecewiseZeroSpreadedTermStructure(
        ql.YieldTermStructureHandle(reference),
        [ql.QuoteHandle(ql.SimpleQuote(x)) for x in (.001, -.002)],
        [anchor + ql.Period(1, ql.Years), anchor + ql.Period(3, ql.Years)],
        ql.Continuous, ql.Daily)
    assert result.dayCounter().name() == independent.dayCounter().name()
    for days in range(1, 1096, 17):
        assert result.discount(anchor+days) == pytest.approx(
            independent.discount(anchor+days), rel=0, abs=1e-14)


def test_secondary_transport_rejects_nonlinear_source_instead_of_resampling():
    from ingot.adapters.market_inputs.curvebuilding_raw_secondary import CurveBuildingSecondaryDependency
    anchor = ql.Date.from_date(ASOF)
    reference = ql.ZeroCurve([anchor, anchor+365, anchor+730],
                             [.03, .02, .06], ql.Actual365Fixed())
    with pytest.raises(CurveBuildingRawError, match="owned jump-free log-linear discount"):
        CurveBuildingSecondaryDependency.from_curve("REF", reference)


@pytest.mark.parametrize(("index_name", "native_knots", "lockout"), [
    ("USD-LIBOR-3M", (.98266938392903325, .94495798178519896, .9088444881584623), 0),
    ("USD-SOFR", (.98288094309092999, .94512004155705365, .90901219151927082), 2),
])
def test_raw_bma_separate_curves_payment_lags_and_reference_index(
        tmp_path, index_name, native_knots, lockout):
    """Independent pinned C++ BMASwapRateHelper (native BMA settlement day=1)."""
    from ingot.market_builders.curve_nodes import DiscountCurveNodes

    anchor = ql.Date.from_date(ASOF)
    config = tmp_path / "curveconfig.xml"
    quotes = [f"BMA_SWAP/RATIO/USD/3M/{k}Y" for k in (1, 2, 3)]
    quote_nodes = "".join(f"<Quote>{key}</Quote>" for key in quotes)
    config.write_text(f"""<CurveConfiguration><YieldCurves>
      <YieldCurve><CurveId>MUNICIPAL</CurveId><Currency>USD</Currency>
      <DiscountCurve>DISCOUNT</DiscountCurve><Segments><Simple>
      <Type>BMA Basis Swap</Type><Quotes>{quote_nodes}</Quotes>
      <Conventions>BMA</Conventions><ProjectionCurve>REFERENCE</ProjectionCurve>
      </Simple></Segments></YieldCurve></YieldCurves></CurveConfiguration>""")
    conventions = tmp_path / "conventions.xml"
    conventions.write_text(f"""<Conventions><BMABasisSwap><Id>BMA</Id>
      <Index>{index_name}</Index><BMAIndex>USD-SIFMA</BMAIndex>
      <BMAPaymentCalendar>TARGET</BMAPaymentCalendar>
      <BMAPaymentConvention>Following</BMAPaymentConvention>
      <BMAPaymentLag>3</BMAPaymentLag><IndexPaymentCalendar>US</IndexPaymentCalendar>
      <IndexPaymentConvention>Following</IndexPaymentConvention>
      <IndexPaymentLag>2</IndexPaymentLag><IndexSettlementDays>5</IndexSettlementDays>
      <IndexPaymentPeriod>6M</IndexPaymentPeriod>
      <OvernightLockouDays>{lockout}</OvernightLockouDays>
      </BMABasisSwap></Conventions>""")
    market = tmp_path / "market.txt"
    market.write_text("".join(f"20160205 {key} {quote:.17g}\n"
                              for key, quote in zip(quotes, (.7, .75, .8))))
    fixings = tmp_path / "fixings.txt"
    bma = ql.BMAIndex()
    fixings.write_text("".join(f"{(anchor-k).ISO()} USD-SIFMA .021\n"
                               for k in range(1, 41)
                               if bma.isValidFixingDate(anchor-k)))
    discount = DiscountCurveNodes.from_quantlib(
        [anchor, anchor+340, anchor+880, anchor+1826],
        [1., .993, .951, .902]).to_quantlib(ql.Actual365Fixed())
    projection = DiscountCurveNodes.from_quantlib(
        [anchor, anchor+364, anchor+715, anchor+1826],
        [1., .977, .931, .815]).to_quantlib(ql.Actual360())
    closure = build_curvebuilding_secondary_curves(
        CurveBuildingSecondarySources(config, conventions, market, fixings, ASOF),
        ("MUNICIPAL",), {"DISCOUNT": discount, "REFERENCE": projection})
    curve = closure.curves["MUNICIPAL"]
    assert [d.serialNumber() for d in curve.dates()] == [42405, 42782, 43146, 43510]
    assert curve.discounts() == pytest.approx((1., *native_knots), rel=0., abs=3e-12)
    assert max(abs(p.residual) for p in closure.bma_pillars) < 1e-8
    assert {v.curve_id: v.day_counter_name for v in closure.dependencies} == {
        "DISCOUNT": "Actual/365 (Fixed)", "REFERENCE": "Actual/360"}
    binding, = closure.bma_bindings
    assert binding.discount_curve_id == "DISCOUNT"
    assert binding.projection_curve_id == "REFERENCE"
    assert binding.index_id == index_name
    assert binding.index_settlement_days == 5
    assert binding.index_payment_period == "6M" and binding.index_payment_lag == 2
    assert binding.overnight_lockout_days == lockout
    assert binding.requested_bma_payment_lag == 3
    assert binding.effective_bma_payment_lag == 0


def test_secondary_transport_rejects_jump_curve_without_owned_no_jump_receipt():
    from ingot.adapters.market_inputs.curvebuilding_raw_secondary import CurveBuildingSecondaryDependency
    anchor = ql.Date.from_date(ASOF)
    curve = ql.DiscountCurve(
        [anchor, anchor+365, anchor+730], [1., .97, .93], ql.Actual365Fixed(),
        ql.NullCalendar(), [ql.QuoteHandle(ql.SimpleQuote(.98))], [anchor+180])
    with pytest.raises(CurveBuildingRawError, match="owned jump-free"):
        CurveBuildingSecondaryDependency.from_curve("REF", curve)


def test_bma_fallback_to_selected_projection_and_explicit_unsupported_modes():
    from ingot.adapters.report_inputs.curvebuilding_source_candidates import secondary_dependency_ids
    curve = ET.fromstring("""<YieldCurve><Currency>USD</Currency><DiscountCurve/>
      <Segments><Simple><Type>BMA Basis Swap</Type><Conventions>BMA</Conventions>
      <ProjectionCurve>REF</ProjectionCurve><Quotes>
      <Quote>BMA_SWAP/RATIO/USD/3M/1Y</Quote></Quotes></Simple></Segments></YieldCurve>""")
    conventions = ET.fromstring("""<Conventions><BMABasisSwap><Id>BMA</Id>
      <Index>USD-SOFR</Index><BMAIndex>USD-SIFMA</BMAIndex>
      </BMABasisSwap></Conventions>""")
    quotes = {"BMA_SWAP/RATIO/USD/3M/1Y": .7}
    definition, references, *_ = bma_definition("BMA", curve, conventions, quotes)
    assert definition["discount_curve_id"] == definition["projection_curve_id"] == "REF"
    assert references == {"REF"}
    assert secondary_dependency_ids(curve) == ("REF", "REF")
    assert definition["index_payment_period"] == ql.BMAIndex().tenor()
    # Use only the source's actual typo, not a silently ignored parameter.
    ET.SubElement(conventions.find("BMABasisSwap"), "OvernightLockoutDays").text = "2"
    with pytest.raises(CurveBuildingRawError, match="unsupported or duplicate"):
        bma_definition("BMA", curve, conventions, quotes)
    conventions.find("BMABasisSwap").remove(conventions.find(".//OvernightLockoutDays"))
    ET.SubElement(curve, "YieldCurveDayCounter").text = "A360"
    with pytest.raises(CurveBuildingRawError, match="target interpolation, clock"):
        bma_definition("BMA", curve, conventions, quotes)
