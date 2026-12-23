from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.reports.ore_request import OreReportRequestError


def test_ore_report_request_retains_configured_currency_analytics_and_files():
    root = ET.fromstring("""
        <ORE>
          <Analytics>
            <Analytic type="npv">
              <Parameter name="active">Y</Parameter>
              <Parameter name="baseCurrency">USD</Parameter>
              <Parameter name="outputFileName">prices/npv.csv</Parameter>
            </Analytic>
            <Analytic type="cashflow">
              <Parameter name="active">N</Parameter>
            </Analytic>
          </Analytics>
        </ORE>
    """)
    request = read_ore_report_request(root)
    npv = request.by_name["npv"]
    assert request.base_currency == "USD"
    assert npv.active
    assert not request.by_name["cashflow"].active
    assert request.active_by_name == {"npv": npv}
    assert npv.output_file("default.csv") == "prices/npv.csv"
    with pytest.raises(TypeError):
        npv.parameters["baseCurrency"] = "EUR"
    with pytest.raises(TypeError):
        request.active_by_name["cashflow"] = npv


def test_active_analytics_require_a_configured_active_flag():
    request = read_ore_report_request(ET.fromstring("""
        <ORE><Analytics><Analytic type="npv">
          <Parameter name="baseCurrency">EUR</Parameter>
        </Analytic></Analytics></ORE>
    """))
    with pytest.raises(OreReportRequestError, match="no active flag"):
        _ = request.active_by_name


@pytest.mark.parametrize("xml", [
    "<ORE><Analytics><Analytic type='npv'><Parameter name='active'>Y</Parameter><Parameter name='active'>N</Parameter></Analytic></Analytics></ORE>",
    "<ORE><Analytics><Analytic type='npv'><Parameter name='active'>Y</Parameter></Analytic><Analytic type='npv'><Parameter name='active'>N</Parameter></Analytic></Analytics></ORE>",
])
def test_ore_report_request_rejects_duplicate_analytic_parameters(xml):
    with pytest.raises(OreReportRequestError):
        read_ore_report_request(ET.fromstring(xml))


def test_ore_report_request_rejects_path_escape():
    root = ET.fromstring("""
        <ORE><Analytics><Analytic type="npv">
          <Parameter name="active">Y</Parameter>
          <Parameter name="outputFileName">../npv.csv</Parameter>
        </Analytic></Analytics></ORE>
    """)
    request = read_ore_report_request(root)
    with pytest.raises(OreReportRequestError, match="unsafe"):
        request.by_name["npv"].output_file("npv.csv")


def test_active_flag_is_case_insensitive_for_required_report_selection():
    root = ET.fromstring('''
      <ORE><Analytics>
        <Analytic type="curves"><Parameter name="active"> y </Parameter></Analytic>
        <Analytic type="cashflow"><Parameter name="active"> n </Parameter></Analytic>
      </Analytics></ORE>''')
    request = read_ore_report_request(root)
    assert tuple(request.active_by_name) == ("curves",)
    assert request.active_by_name["curves"].parameter("active") == "Y"


@pytest.mark.parametrize(("setup", "npv", "expected"), [
    ("USD", "", "USD"),
    ("", "JPY", "JPY"),
    ("EUR", "EUR", "EUR"),
    ("USD", "EUR", "USD"),
    ("", "", None),
])
def test_setup_currency_precedes_npv_currency(setup, npv, expected):
    setup_xml = f'<Setup><Parameter name="baseCurrency">{setup}</Parameter></Setup>' if setup else ""
    npv_xml = f'<Parameter name="baseCurrency">{npv}</Parameter>' if npv else ""
    root = ET.fromstring(f"""
      <ORE>{setup_xml}<Analytics><Analytic type="npv">
        <Parameter name="active">Y</Parameter>{npv_xml}
      </Analytic></Analytics></ORE>
    """)
    assert read_ore_report_request(root).base_currency == expected
