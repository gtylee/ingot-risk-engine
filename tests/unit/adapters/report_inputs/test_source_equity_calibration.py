"""Source quote contracts and fail-closed legacy equity calibration scope."""
from datetime import date
from math import log
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.source_equity_curves import (
    build_source_equity_atm, build_source_equity_dividend, equity_definition,
)
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.report_inputs.source_equity_demand import equity_report_demand


def _curve_config(mode):
    tag, key = ("EQUITY_DIVIDEND/RATE", "1Y") if mode == "DividendYield" else ("EQUITY_FWD/PRICE", "20250616")
    return ET.fromstring(f"""<CurveConfiguration><EquityCurves><EquityCurve>
        <CurveId>TEST_EQUITY</CurveId><Currency>CAD</Currency>
        <ForecastingCurve>FUNDING_CAD</ForecastingCurve><Type>{mode}</Type>
        <SpotQuote>EQUITY/PRICE/TEST_EQUITY/CAD</SpotQuote>
        <Quotes><Quote>{tag}/TEST_EQUITY/CAD/{key}</Quote></Quotes>
        <DayCounter>A365</DayCounter>
        </EquityCurve></EquityCurves><EquityVolatilities><EquityVolatility>
        <CurveId>TEST_EQUITY</CurveId><Currency>CAD</Currency>
        <Dimension>ATM</Dimension><Expiries>1Y</Expiries>
        </EquityVolatility></EquityVolatilities></CurveConfiguration>""")


def _build_from_quotes(tmp_path, mode, *, with_vol=True):
    asof = date(2024, 6, 14)
    today = ql.Date.from_date(asof)
    # Separate clocks ensure ForwardPrice uses t in the dividend clock rather
    # than querying the physical funding curve at the equivalent calendar day.
    dc = ql.Actual360()
    forecast = ql.ZeroCurve([today, today+365, today+720], [.03,.052,.041], dc)
    source = _curve_config(mode)
    reference = "Equity/CAD/TEST_EQUITY"
    root = equity_definition(source, reference=reference)
    qid = root.findtext("Quotes/Quote")
    market = tmp_path / "raw.txt"
    market.write_text(
        "20240614 EQUITY/PRICE/TEST_EQUITY/CAD 110.0\n"
        f"20240614 {qid} {'.013' if mode == 'DividendYield' else '115.5'}\n"
        + ("20240614 EQUITY_OPTION/RATE_LNVOL/TEST_EQUITY/CAD/1Y/ATMF 0.2705\n" if with_vol else ""),
    )
    result = build_source_equity_dividend(
        root, reference=reference, asof=asof, forecast_reference="Yield/CAD/FUNDING_CAD",
        forecast=forecast, market_file=market,
    )
    return result, asof, today, market, source


def test_forward_implied_dividend_uses_dividend_time_not_forecast_calendar_date(tmp_path):
    result, asof, today, market, source = _build_from_quotes(tmp_path, "ForwardPrice")
    maturity = ql.Date(16, 6, 2025)
    years = ql.Actual365Fixed().yearFraction(today, maturity)
    forward = result.forecast
    source_rate = log(110.0 / 115.5)/years + forward.zeroRate(years, ql.Continuous).rate()
    assert result.curve.zeroRate(years, ql.Continuous).rate() == pytest.approx(source_rate, abs=1e-14)
    calendar_rate = log(110.0 / 115.5)/years + forward.zeroRate(
        maturity, ql.Actual360(), ql.Continuous).rate()
    assert abs(source_rate - calendar_rate) > 1e-5
    atm = build_source_equity_atm(
        source, reference="EquityVolatility/CAD/TEST_EQUITY", dividend=result, asof=asof, market_file=market)
    assert atm.point.expiry == date(2025, 6, 16)  # 1Y Saturday, unadjusted date is not the quote node
    assert atm.point.volatility == pytest.approx(.2705, abs=1e-15)
    assert (atm.display_calendar, atm.display_day_counter) == ("na", "A365")


def test_atm_requires_real_source_quote_and_no_global_or_local_report_grid(tmp_path):
    result, asof, _, market, source = _build_from_quotes(tmp_path, "DividendYield", with_vol=False)
    args = dict(reference="EquityVolatility/CAD/TEST_EQUITY", dividend=result, asof=asof, market_file=market)
    with pytest.raises(ValueError, match="market quote is missing"):
        build_source_equity_atm(source, **args)
    market.write_text(market.read_text() + "20240614 EQUITY_OPTION/RATE_LNVOL/TEST_EQUITY/CAD/1Y/ATMF 0.22\n")
    global_section = ET.SubElement(ET.SubElement(source, "ReportConfiguration"), "EquityVolatilities")
    grid = ET.SubElement(global_section, "Report")
    ET.SubElement(grid, "ReportOnMoneynessGrid").text = "true"
    with pytest.raises(ValueError, match="report grid.*unsupported"):
        build_source_equity_atm(source, **args)
    local = ET.SubElement(source.find("./EquityVolatilities/EquityVolatility"), "Report")
    ET.SubElement(local, "ReportOnMoneynessGrid").text = "false"
    assert build_source_equity_atm(source, **args).point.volatility == .22
    ET.SubElement(local, "Expiries").text = "1Y"
    with pytest.raises(ValueError, match="report grid.*unsupported"):
        build_source_equity_atm(source, **args)


def test_dormant_declarations_do_not_become_lazy_market_objects(tmp_path):
    market = tmp_path / "todaysmarket.xml"
    market.write_text("""<TodaysMarket><EquityCurves id="default">
        <EquityCurve name="TEST_EQUITY">Equity/CAD/TEST_EQUITY</EquityCurve>
        </EquityCurves><EquityVolatilities id="default">
        <EquityVolatility name="TEST_EQUITY">EquityVolatility/CAD/TEST_EQUITY</EquityVolatility>
        </EquityVolatilities></TodaysMarket>""")
    sim = ET.fromstring("<Simulation><CrossAssetModel/><Market/></Simulation>")
    run = ET.fromstring("<ORE><Setup/></ORE>")
    role = resolve_pricing_configuration(market, "default")
    assembly = SimpleNamespace(source_files={"marketConfigFile":market},
        product_types=("Swap",), roles={"simulation":SimpleNamespace(selector=role)},
        report_request=SimpleNamespace(active_by_name={"xva":object()}))
    assert not equity_report_demand(assembly, run, sim).requested
    ET.SubElement(run.find("Setup"), "Parameter", name="lazyMarketBuilding").text = "N"
    demanded = equity_report_demand(assembly, run, sim)
    assert demanded.requested and not demanded.selected and "eager" in demanded.blockers[0]


def test_equity_dividend_cannot_duplicate_a_native_yield_report_id(tmp_path):
    market = tmp_path / "todaysmarket.xml"
    market.write_text("""<TodaysMarket>
        <DiscountingCurves id="default">
          <DiscountingCurve currency="CAD">Yield/CAD/PHYSICAL_CURVE</DiscountingCurve>
        </DiscountingCurves>
        <EquityCurves id="default">
          <EquityCurve name="ACTIVE">Equity/CAD/PHYSICAL_CURVE</EquityCurve>
          <EquityCurve name="OTHER">Equity/CAD/DIFFERENT</EquityCurve>
        </EquityCurves>
        </TodaysMarket>""")
    sim = ET.fromstring("""<Simulation><CrossAssetModel/><Market><Equities>
        <Names><Name>ACTIVE</Name><Name>OTHER</Name></Names>
        </Equities></Market></Simulation>""")
    role = resolve_pricing_configuration(market, "default")
    assembly = SimpleNamespace(source_files={"marketConfigFile": market},
        product_types=("Swap",), roles={"simulation": SimpleNamespace(selector=role)},
        report_request=SimpleNamespace(active_by_name={"xva": object()}))
    report = equity_report_demand(assembly, ET.fromstring("<ORE/>"), sim)
    assert [item.name for item in report.selected] == ["OTHER"]
    assert report.blockers == ("ACTIVE: equity dividend shares a native yieldCurve report identity",)


def test_equity_overlay_requires_preflight_bound_calendar_and_preserves_its_atm_roll(tmp_path):
    from ingot.adapters.exposure_calendar_guard import LINEAR_EXPOSURE, exposure_calendar_preflight
    from ingot.adapters.report_inputs.deferred_equity import _require_bound_calendar
    from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker

    result, asof, _, market, source = _build_from_quotes(tmp_path, "DividendYield")
    entry = tmp_path / "ore.xml"
    entry.write_text("""<ORE><Setup><Parameter name="inputPath">.</Parameter>
        <Parameter name="calendarAdjustment">calendar.xml</Parameter></Setup></ORE>""")
    calendar = tmp_path / "calendar.xml"
    assembly = SimpleNamespace(entrypoint=entry, source_files={"calendarAdjustment": calendar})

    def amend(name):
        calendar.write_text(f"""<CalendarAdjustments><Calendar name="{name}">
            <AdditionalHolidays><Date>2025-06-16</Date></AdditionalHolidays><AdditionalBusinessDays/>
            </Calendar></CalendarAdjustments>""")

    args = dict(reference="EquityVolatility/CAD/TEST_EQUITY", dividend=result,
                asof=asof, market_file=market)
    amend("CAD")
    assert build_source_equity_atm(source, **args).point.expiry == date(2025, 6, 16)
    with pytest.raises(ValueError, match="requires preflight-bound"):
        _require_bound_calendar(assembly)
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(entry, LINEAR_EXPOSURE):
        assert _require_bound_calendar(assembly)
        assert build_source_equity_atm(source, **args).point.expiry == date(2025, 6, 17)
    assert build_source_equity_atm(source, **args).point.expiry == date(2025, 6, 16)

    amend("UNMAPPED")   # literal native alias of the shared WeekendsOnly quote calendar
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(entry, LINEAR_EXPOSURE):
        with pytest.raises(ValueError, match="amended WeekendsOnly"):
            _require_bound_calendar(assembly)
