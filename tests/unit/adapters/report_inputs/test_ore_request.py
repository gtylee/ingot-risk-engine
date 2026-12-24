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


def test_setup_option_contract_reports_consumed_inert_and_unsupported_values():
    from ingot.reports.ore_request import OreOptionStatus

    root = ET.fromstring("""
      <ORE><Setup><Parameter name="csvSeparator">;</Parameter></Setup>
        <Analytics><Analytic type="sensitivity">
          <Parameter name="active">Y</Parameter>
          <Parameter name="parSensitivity">N</Parameter>
          <Parameter name="outputJacobi">Y</Parameter>
        </Analytic></Analytics>
      </ORE>
    """)
    request = read_ore_report_request(root)
    csv = request.setup_options["csvSeparator"]
    assert request.csv_separator == ";"
    assert (csv.configured_value, csv.default_value, csv.status, csv.owner) == (
        ";", ",", OreOptionStatus.CONSUMED, "ordinary NPV/cashflow CSV writer")
    na = request.setup_options["reportNaString"]
    assert (na.effective_value, na.default_value, na.status) == (
        "#N/A", "#N/A", OreOptionStatus.CONSUMED)
    jacobi = request.option_contract("sensitivity", "outputJacobi")
    assert jacobi.status is OreOptionStatus.NATIVE_INERT
    assert jacobi.reason.startswith("pinned native PricingAnalytic")

    unsupported = read_ore_report_request(ET.fromstring("""
      <ORE><Setup><Parameter name="csvCommentReportHeader">!</Parameter></Setup>
        <Analytics><Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic></Analytics>
      </ORE>
    """)).setup_options["csvCommentReportHeader"]
    assert unsupported.status is OreOptionStatus.UNSUPPORTED

    native_default = read_ore_report_request(ET.fromstring("""
      <ORE><Setup><Parameter name="csvCommentReportHeader">#</Parameter></Setup>
        <Analytics><Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic></Analytics>
      </ORE>
    """)).setup_options["csvCommentReportHeader"]
    assert native_default.status is OreOptionStatus.NATIVE_INERT


@pytest.mark.parametrize("separator", ["", "ab", '"', "\\", "\n"])
def test_setup_csv_separator_requires_one_csv_safe_character(separator):
    xml = f"""<ORE><Setup><Parameter name="csvSeparator">{separator}</Parameter></Setup>
        <Analytics><Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic></Analytics></ORE>"""
    with pytest.raises(OreReportRequestError, match="csvSeparator"):
        _ = read_ore_report_request(ET.fromstring(xml)).csv_separator


def test_native_boolean_contract_does_not_accept_unproven_case_variants():
    root = ET.fromstring("""
      <ORE><Analytics><Analytic type="sensitivity">
        <Parameter name="active">Y</Parameter>
        <Parameter name="parSensitivity">N</Parameter>
        <Parameter name="outputJacobi">YeS</Parameter>
      </Analytic></Analytics></ORE>
    """)
    with pytest.raises(OreReportRequestError, match="pinned ORE boolean token"):
        read_ore_report_request(root).option_contract("sensitivity", "outputJacobi")
