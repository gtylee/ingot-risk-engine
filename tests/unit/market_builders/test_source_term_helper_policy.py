"""ORE term helper controls must not depend on ambient QuantLib state."""
from datetime import date
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.errors import UnsupportedInputError
from ingot.market_builders.helper_ql_state import source_curve_ql_state

ASOF = date(2020, 1, 2)
QUOTES = (("5D", "1Y", .03), ("5D", "5Y", .045), ("5D", "10Y", .05))


def _stage(tmp_path, *, quotes=QUOTES, float_frequency=None, coupon_type="Averaging",
           pillar="LastRelevantPillarDate", duplicate="KeepLast"):
    conventions = ET.fromstring(
        "<Conventions><Swap><Id>TERM</Id><FixedFrequency>Annual</FixedFrequency>"
        "<FixedDayCounter>A360</FixedDayCounter><Index>EUR-EURIBOR-6M</Index></Swap></Conventions>"
    )
    # FixedCalendar and FixedConvention intentionally omitted: ORE uses index defaults.
    if float_frequency:
        swap = conventions.find("Swap")
        ET.SubElement(swap, "FloatFrequency").text = float_frequency
        ET.SubElement(swap, "SubPeriodsCouponType").text = coupon_type
    cfg = ET.fromstring(
        "<CurveConfiguration><YieldCurves><YieldCurve><CurveId>TERM6M</CurveId>"
        "<Currency>EUR</Currency><DiscountCurve>TERM6M</DiscountCurve>"
        "<Segments><Simple><Type>Swap</Type><Conventions>TERM</Conventions><Quotes/>"
        "</Simple></Segments><InterpolationVariable>Discount</InterpolationVariable>"
        "<InterpolationMethod>LogLinear</InterpolationMethod><YieldCurveDayCounter>A365</YieldCurveDayCounter>"
        "<Extrapolation>true</Extrapolation></YieldCurve></YieldCurves></CurveConfiguration>"
    )
    segment = cfg.find("./YieldCurves/YieldCurve/Segments/Simple")
    ET.SubElement(segment, "PillarChoice").text = pillar
    ET.SubElement(segment, "DuplicatePillarPolicy").text = duplicate
    lines = []
    for lag, tenor, value in quotes:
        key = f"IR_SWAP/RATE/EUR/{lag}/6M/{tenor}"
        ET.SubElement(segment.find("Quotes"), "Quote").text = key
        lines.append(f"{ASOF:%Y%m%d} {key} {value:.17g}")
    paths = [tmp_path / "curve.xml", tmp_path / "conventions.xml", tmp_path / "market.txt"]
    ET.ElementTree(cfg).write(paths[0])
    ET.ElementTree(conventions).write(paths[1])
    paths[2].write_text("\n".join(lines) + "\n")
    return dict(asof=ASOF, curve_config_file=paths[0], conventions_file=paths[1], market_file=paths[2])


def _reference(*, at_par, quotes, pillar=ql.Pillar.LastRelevantDate):
    # Independent QL helper with the pinned native ORE Null fixing-days
    # argument and index defaults, not an INGOT factory or quote-key lag.
    with source_curve_ql_state(ASOF, at_par_coupons=at_par):
        index = ql.Euribor6M()
        helpers = [ql.SwapRateHelper(
            value, ql.Period(tenor), index.fixingCalendar(), ql.Annual,
            index.businessDayConvention(), ql.Actual360(), index, ql.QuoteHandle(),
            ql.Period(0, ql.Days), ql.YieldTermStructureHandle(), index.fixingDays(), pillar,
        ) for _, tenor, value in quotes]
        curve = ql.PiecewiseLogLinearDiscount(ql.Date.from_date(ASOF), helpers, ql.Actual365Fixed())
        curve.discount(curve.maxDate())
        return tuple(d.to_date() for d in curve.dates()), tuple(curve.data())


def _compare(closure, reference):
    dates, values = reference
    assert tuple(d.to_date() for d in closure.curve.dates()) == dates
    np.testing.assert_allclose([closure.curve.discount(d) for d in closure.curve.dates()],
                               values, rtol=0., atol=2e-12)
    assert all(abs(p.residual) < 1e-9 for p in closure.pillars)
    assert tuple(p.maturity for p in closure.pillars) == dates[1:]


@pytest.mark.parametrize("at_par", [True, False])
def test_term_source_lag_and_coupon_policy_match_pinned_quantlib(tmp_path, at_par):
    source = _stage(tmp_path)
    expected = _reference(at_par=at_par, quotes=QUOTES)
    old = ql.IborCoupon.usingAtParCoupons()
    other_date = ql.Date(5, ql.March, 2022)
    with source_curve_ql_state(other_date.to_date(), at_par_coupons=not at_par):
        # Both generic and independent source CCS routes explicitly select
        # their requested coupon policy, and restore ambient state on exit.
        typed = build_ore_helper_curve(curve_id="TERM6M", at_par_coupons=at_par,
                                       capture_cashflows=True, **source)
        raw = build_ccs_source_yield_curve(reference="Yield/EUR/TERM6M", available_curves={},
                                           at_par_coupons=at_par, capture_cashflows=True, **source)
        assert ql.IborCoupon.usingAtParCoupons() == (not at_par)
        assert ql.Settings.instance().evaluationDate == other_date
    assert ql.IborCoupon.usingAtParCoupons() == old
    assert typed.spec.at_par_coupons == at_par
    assert len(typed.cashflows) == len(raw.cashflows) == len(QUOTES)
    _compare(typed, expected)
    _compare(raw, expected)
    assert abs(expected[1][-1] - _reference(at_par=not at_par, quotes=QUOTES)[1][-1]) > 1e-7


@pytest.mark.parametrize("policy,keep", [("KeepFirst",0),("KeepLast",1)])
def test_duplicate_pillar_policy_selects_actual_helper(tmp_path, policy, keep):
    quotes = (("2D","1Y",.03), ("5D","1Y",.04), *QUOTES[1:])
    source = _stage(tmp_path, quotes=quotes, duplicate=policy)
    expected = _reference(at_par=True, quotes=(quotes[keep], *quotes[2:]))
    typed = build_ore_helper_curve(curve_id="TERM6M", **source)
    raw = build_ccs_source_yield_curve(reference="Yield/EUR/TERM6M", available_curves={}, **source)
    assert typed.pillars[0].quote == raw.pillars[0].quote == quotes[keep][2]
    _compare(typed, expected)
    _compare(raw, expected)


@pytest.mark.parametrize("policy", ["ThrowError", "KeepAll"])
def test_duplicate_pillars_fail_closed_without_source_supported_solver(tmp_path, policy):
    source = _stage(tmp_path, quotes=(("2D","1Y",.03),("5D","1Y",.04)), duplicate=policy)
    for builder in (lambda: build_ore_helper_curve(curve_id="TERM6M", **source),
                    lambda: build_ccs_source_yield_curve(reference="Yield/EUR/TERM6M",
                                                        available_curves={}, **source)):
        with pytest.raises(UnsupportedInputError, match="duplicate pillar"):
            builder()


def test_nonstandard_term_pillar_uses_maturity_geometry(tmp_path):
    quotes = (("5D","1Y",.03), ("5D","15M",.039), *QUOTES[1:])
    source = _stage(tmp_path, quotes=quotes, pillar="MaturityPillarDate")
    expected = _reference(at_par=False, quotes=quotes, pillar=ql.Pillar.MaturityDate)
    for closure in (
        build_ore_helper_curve(curve_id="TERM6M", at_par_coupons=False, **source),
        build_ccs_source_yield_curve(reference="Yield/EUR/TERM6M", available_curves={},
                                     at_par_coupons=False, **source),
    ):
        _compare(closure, expected)



def test_subperiod_source_modes_are_distinct_and_multi_pillar_fails_closed(tmp_path):
    results = {}
    for coupon_type in ("Averaging", "Compounding"):
        source = _stage(tmp_path, float_frequency="Annual", coupon_type=coupon_type)
        generic = build_ore_helper_curve(curve_id="TERM6M", capture_cashflows=True, **source)
        raw = build_ccs_source_yield_curve(reference="Yield/EUR/TERM6M", available_curves={},
                                           capture_cashflows=True, **source)
        assert generic.pillars == raw.pillars
        assert generic.cashflows == raw.cashflows
        assert all(group.helper_type == "Subperiod Swap" for group in generic.cashflows)
        assert all(abs(p.residual) < 1e-10 for p in generic.pillars)
        results[coupon_type] = generic.curve.discount(generic.curve.dates()[-1])
    assert abs(results["Averaging"] - results["Compounding"]) > 1e-5
    source = _stage(tmp_path, pillar="StartDateAndMaturityDate")
    with pytest.raises(UnsupportedInputError, match="PillarChoice"):
        build_ore_helper_curve(curve_id="TERM6M", **source)


def test_adjacent_segment_priorities_use_native_minimum_distance(tmp_path):
    source = _stage(tmp_path, quotes=(("5D","1Y",.03),("5D","2Y",.038),*QUOTES[1:]))
    config = ET.parse(source["curve_config_file"])
    segments = config.getroot().find("./YieldCurves/YieldCurve/Segments")
    first = segments[0]
    ET.SubElement(first, "Priority").text = "2"
    second = ET.SubElement(segments, "Simple")
    ET.SubElement(second, "Type").text = "Swap"
    ET.SubElement(second, "Conventions").text = "TERM"
    ET.SubElement(second, "Priority").text = "0"
    other = ET.SubElement(second, "Quotes")
    # Native first segment's 2Y pillar overlaps a higher-priority second
    # segment. First segment's 5Y and 10Y also disappear, not just duplicates.
    ET.SubElement(other, "Quote").text = "IR_SWAP/RATE/EUR/2D/6M/2Y"
    with source["market_file"].open("a") as stream:
        stream.write("20200102 IR_SWAP/RATE/EUR/2D/6M/2Y 0.041\n")
    config.write(source["curve_config_file"])
    expected = _reference(at_par=True, quotes=(("5D","1Y",.03),("2D","2Y",.041)))
    for closure in (
        build_ore_helper_curve(curve_id="TERM6M", **source),
        build_ccs_source_yield_curve(reference="Yield/EUR/TERM6M", available_curves={}, **source),
    ):
        _compare(closure, expected)
