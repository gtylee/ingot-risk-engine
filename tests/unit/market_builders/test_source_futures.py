"""Source futures date and realized fixing conventions; no native oracle required."""
from datetime import date
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.errors import UnsupportedInputError
from ingot.market_builders.future_helper import (
    _index, future_contract_price, future_dates,
)
from ingot.market_builders.futures import FutureQuote, build_imm_future_snapshot

ASOF = date(2016, 2, 5)


def _stage(tmp, *, overnight=True, method="Averaging", rule=None):
    curve = ET.fromstring(
        "<CurveConfiguration><YieldCurves><YieldCurve><CurveId>FUT</CurveId>"
        "<Currency>EUR</Currency><DiscountCurve>FUT</DiscountCurve>"
        "<Segments><Simple><Type>Future</Type><Conventions>FUTURE</Conventions><Quotes/>"
        "</Simple></Segments><InterpolationVariable>Discount</InterpolationVariable>"
        "<InterpolationMethod>LogLinear</InterpolationMethod><YieldCurveDayCounter>A365</YieldCurveDayCounter>"
        "<Extrapolation>true</Extrapolation></YieldCurve></YieldCurves></CurveConfiguration>"
    )
    terms = ET.fromstring("<Conventions><Future><Id>FUTURE</Id></Future></Conventions>")
    convention = terms.find("Future")
    ET.SubElement(convention, "Index").text = "EUR-EONIA" if overnight else "EUR-EURIBOR-6M"
    ET.SubElement(convention, "DateGenerationRule").text = rule or (
        "FirstDayOfMonth" if overnight else "SecondThursday")
    ET.SubElement(convention, "OvernightIndexFutureNettingType").text = method
    keys = {}
    if overnight:
        months = ((1,99.1),(2,99.4),(3,100.15),(4,100.25))
        prefix, tenor = "OI", "1M"
    else:
        months = ((1,99.1),(3,100.15),(9,100.25))
        prefix, tenor = "MM", "6M"
    container = curve.find("./YieldCurves/YieldCurve/Segments/Simple/Quotes")
    for month, value in months:
        key = f"{prefix}_FUTURE/PRICE/EUR/2016-{month:02d}/TEST:CONTRACT/{tenor}"
        ET.SubElement(container, "Quote").text = key
        keys[key] = value
    fixing = tmp / "fixings.txt"
    fixing.write_text("\n".join(f"201602{day:02d} EUR-EONIA 0.01{day}" for day in range(1,5))+"\n")
    config, conventions, market = (tmp/name for name in ("curve.xml","terms.xml","market.txt"))
    ET.ElementTree(curve).write(config); ET.ElementTree(terms).write(conventions)
    market.write_text("\n".join(f"20160205 {key} {value}" for key,value in keys.items())+"\n")
    return dict(asof=ASOF,curve_config_file=config,conventions_file=conventions,
                market_file=market,fixings_file=fixing)


@pytest.mark.parametrize("method", ["Averaging", "Compounding"])
def test_partial_overnight_future_uses_exact_source_fixings_and_restores_history(tmp_path, method):
    source = _stage(tmp_path, method=method)
    index = ql.Eonia(); old = index.timeSeries()
    original = tuple(zip(old.dates(),old.values()))
    try:
        index.clearFixings()
        index.addFixing(ql.Date(1,2,2016), .5)
        index.addFixing(ql.Date(5,2,2016), .6)
        ambient = tuple(zip(index.timeSeries().dates(),index.timeSeries().values()))
        closure = build_ore_helper_curve(curve_id="FUT", capture_cashflows=True, **source)
        raw = build_ccs_source_yield_curve(reference="Yield/EUR/FUT",available_curves={},
                                           capture_cashflows=True, **source)
        assert tuple(zip(index.timeSeries().dates(),index.timeSeries().values())) == ambient
    finally:
        index.clearFixings()
        if original:
            index.addFixings([row[0] for row in original],[row[1] for row in original])
    assert closure.pillars == raw.pillars and closure.cashflows == raw.cashflows
    assert len(closure.pillars) == 3
    assert all(p.quote > 0 and abs(p.residual) <= 1e-8 for p in closure.pillars)
    assert tuple(p.maturity for p in closure.pillars) == (date(2016,3,1),date(2016,4,1),date(2016,5,2))
    assert all(group.helper_type == "Short OI Future" for group in closure.cashflows)
    assert all(len(group.cashflows) == 6 for group in closure.cashflows)
    assert closure.cashflows[0].cashflows[0].accrued_amount != 0.
    # Existing ambient fixing must not satisfy missing raw history.
    bad = dict(source); bad.pop("fixings_file")
    with pytest.raises(UnsupportedInputError, match="missing source fixing"):
        build_ore_helper_curve(curve_id="FUT", **bad)


def test_second_thursday_money_market_future_and_negative_rate_quotes(tmp_path):
    source = _stage(tmp_path, overnight=False)
    closure = build_ore_helper_curve(curve_id="FUT",capture_cashflows=True,**source)
    assert len(closure.pillars) == 2
    assert closure.pillars[0].quote > 100
    assert closure.cashflows[0].cashflows[0].accrual_start_date == date(2016,3,10)
    assert all(abs(p.residual)<=1e-8 for p in closure.pillars)
    snapshot = build_imm_future_snapshot(date(2026,1,5), (
        FutureQuote("negative","EUR-EURIBOR-3M",date(2026,3,18),100.25),),
        index_name="EUR-EURIBOR-3M")
    assert snapshot["knots"][-1][1] > 1.


def test_overnight_future_explicit_native_maturity_pillar_rejected(tmp_path):
    source = _stage(tmp_path)
    config = ET.parse(source["curve_config_file"])
    segment = config.find("./YieldCurves/YieldCurve/Segments/Simple")
    ET.SubElement(segment, "PillarChoice").text = "MaturityPillarDate"
    config.write(source["curve_config_file"])
    with pytest.raises(UnsupportedInputError, match="requires LastRelevantPillarDate"):
        build_ore_helper_curve(curve_id="FUT", **source)


def test_source_future_fixing_changes_curve_and_receipt(tmp_path):
    source = _stage(tmp_path)
    before = build_ore_helper_curve(curve_id="FUT", **source)
    fixing = source["fixings_file"]
    fixing.write_text(fixing.read_text().replace("0.011", "0.05"))
    after = build_ore_helper_curve(curve_id="FUT", **source)
    assert dict(before.source_sha256)["fixing_data_file"] != dict(after.source_sha256)["fixing_data_file"]
    end = ql.Date(1, 3, 2016)
    assert abs(before.curve.discount(end) - after.curve.discount(end)) > 1e-5


@pytest.mark.parametrize("method", ["Averaging", "Compounding"])
def test_overnight_future_consumes_published_asof_fixing_when_available(tmp_path, method):
    source = _stage(tmp_path, method=method)
    absent = build_ore_helper_curve(curve_id="FUT", **source)
    fixing = source["fixings_file"]
    fixing.write_text(fixing.read_text() + "20160205 EUR-EONIA 0.045\n")
    observed = build_ore_helper_curve(curve_id="FUT", **source)
    assert abs(observed.curve.discount(ql.Date(1, 3, 2016))
               - absent.curve.discount(ql.Date(1, 3, 2016))) > 1e-5
    assert all(abs(p.residual) <= 1e-8 for p in observed.pillars)
