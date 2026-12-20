"""Pristine-window proof for deferred, source-selected dated outright evidence."""
from datetime import date
from hashlib import sha256
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.exposure_calendar_guard import LINEAR_EXPOSURE, exposure_calendar_preflight
from ingot.adapters.report_inputs.deferred_commodity_price import deferred_commodity_price_evidence
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
from ingot.conventions.ore_calendar_aliases import resolve_exact_ore_primitive_calendar


def _assembly(tmp_path, *, edit_date, edit_calendar="GBP", eager=False):
    inputs = tmp_path / "Input"
    inputs.mkdir()
    setup = '<Parameter name="lazyMarketBuilding">false</Parameter>' if eager else ''
    entrypoint = inputs / "ore.xml"
    entrypoint.write_text(
        f'<ORE><Setup><Parameter name="calendarAdjustment">calendar.xml</Parameter>{setup}</Setup></ORE>')
    files = {}
    sources = {
        "calendarAdjustment": ("calendar.xml", f'''
          <CalendarAdjustments><Calendar name="{edit_calendar}">
          <AdditionalHolidays><Date>{edit_date}</Date></AdditionalHolidays>
          <AdditionalBusinessDays/></Calendar></CalendarAdjustments>'''),
        "simulationFile": ("simulation.xml", '''
          <Simulation><CrossAssetModel><Commodities><Commodity>METAL</Commodity></Commodities>
          <CommodityModels><CommoditySchwartz name="METAL"/></CommodityModels>
          </CrossAssetModel></Simulation>'''),
        "marketConfigFile": ("today.xml", '''
          <TodaysMarket><CommodityCurves id="default">
          <CommodityCurve name="METAL">Commodity/GBP/AL</CommodityCurve>
          <CommodityCurve name="INACTIVE">Commodity/GBP/OTHER</CommodityCurve>
          </CommodityCurves></TodaysMarket>'''),
        "curveConfigFile": ("curves.xml", '''
          <CurveConfiguration><CommodityCurves><CommodityCurve>
          <CurveId>AL</CurveId><Currency>GBP</Currency><Extrapolation>true</Extrapolation>
          <SpotQuote>COMMODITY/PRICE/METAL/GBP</SpotQuote>
          <Quotes><Quote>COMMODITY_FWD/PRICE/METAL/GBP/2019-12-24</Quote></Quotes>
          </CommodityCurve></CommodityCurves></CurveConfiguration>'''),
        "marketDataFile": ("data.txt", '''
          2016-02-05 COMMODITY/PRICE/METAL/GBP 12.5
          2016-02-05 COMMODITY_FWD/PRICE/METAL/GBP/2019-12-24 13.2
          '''),
    }
    for key, (filename, contents) in sources.items():
        files[key] = inputs / filename
        files[key].write_text(contents.strip())
    hashes = {"oreXml": sha256(entrypoint.read_bytes()).hexdigest(),
              **{key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()}}
    return SimpleNamespace(
        entrypoint=entrypoint, source_files=files, source_sha256=hashes, asof=date(2016, 2, 5),
        roles={"simulation": SimpleNamespace(selector=SimpleNamespace(
            requested_configuration="risk", selected_configuration="risk"))},
        simulation_source=SimpleNamespace(source_sha256=hashes["simulationFile"]),
        assert_sources_unchanged=lambda: None,
    )


def test_frozen_outright_date_not_rolled_by_effective_source_edit(tmp_path):
    assembly = _assembly(tmp_path, edit_date="2019-12-24")
    original = ql.Date(24, 12, 2019)
    london = resolve_exact_ore_primitive_calendar("GBP")
    assert london.isBusinessDay(original)
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(assembly.entrypoint, LINEAR_EXPOSURE):
        assert not london.isBusinessDay(original)
        result = deferred_commodity_price_evidence(assembly, ET.parse(assembly.entrypoint).getroot())
    assert london.isBusinessDay(original)
    assert result["blockers"] == ()
    assert result["source_sha256"]["calendarAdjustment"] == assembly.source_sha256["calendarAdjustment"]
    (out,) = result["objects"]
    assert out["reference"] == "Commodity/GBP/AL"
    assert out["wire_key"] == ("commodityCurve", "AL")
    assert out["calendar_window"] == {"asof": "2016-02-05", "spot_date": "2016-02-09",
                                      "source_adjustment_dates_outside_window": True}
    assert out["row_count"] == 7
    assert [r[3:] for r in out["rows"] if r[2] == "price"] == [
        ("2016-02-09", "", "", "double", "12.50000000"), ("2019-12-24", "", "", "double", "13.20000000")]


@pytest.mark.parametrize("edit_calendar", ["GBP", "UK", "CHF"])
def test_reject_overlap_including_alias_and_unproved_other_calendar(tmp_path, edit_calendar):
    assembly = _assembly(tmp_path, edit_date="2016-02-08", edit_calendar=edit_calendar)
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(assembly.entrypoint, LINEAR_EXPOSURE):
        result = deferred_commodity_price_evidence(assembly, ET.parse(assembly.entrypoint).getroot())
    assert not result["objects"]
    assert "intersects the commodity T+2 spot window" in result["blockers"][0]


def test_reject_unbound_calendar_file(tmp_path):
    assembly = _assembly(tmp_path, edit_date="2019-12-24")
    result = deferred_commodity_price_evidence(assembly, ET.parse(assembly.entrypoint).getroot())
    assert not result["objects"]
    assert "requires preflight-bound" in result["blockers"][0]


def test_eager_calendar_scope_does_not_claim_source_selection(tmp_path):
    assembly = _assembly(tmp_path, edit_date="2019-12-24", eager=True)
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(assembly.entrypoint, LINEAR_EXPOSURE):
        result = deferred_commodity_price_evidence(assembly, ET.parse(assembly.entrypoint).getroot())
    assert not result["objects"]
    assert "requires a simple lazy market selection" in result["blockers"][0]
