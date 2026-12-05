from pathlib import Path

import pytest

from ingot.ore_definitions.npv import NpvXmlError, parse_npv_report_config


FIXTURES = Path(__file__).parents[2] / "fixtures" / "additional_results"


@pytest.mark.parametrize("example", ["fx", "capfloor", "ccs", "swaption"])
def test_original_exposure_npv_additional_results_parameters(example):
    # These compact fixtures preserve the raw NPV Analytic sections from the
    # four pinned Exposure ore_*.xml requests.
    config = parse_npv_report_config(FIXTURES / f"ore_{example}_npv.xml")
    assert config.active is True
    assert config.base_currency == "EUR"
    assert config.output_file_name == "npv.csv"
    assert config.additional_results is True
    assert config.additional_results_report_precision == 12


def test_full_ore_tree_selects_one_npv_analytic_and_ignores_other_analytics():
    config = parse_npv_report_config('''<ORE><Analytics>
      <Analytic type="cashflow"><Parameter name="active">Y</Parameter></Analytic>
      <Analytic type="NPV"><Parameter name="active">true</Parameter>
        <Parameter name="additionalResults">YES</Parameter>
      </Analytic>
    </Analytics></ORE>''')
    assert config.active is True
    assert config.additional_results is True
    assert config.additional_results_report_precision == 6


def test_ore_defaults_and_empty_values_are_preserved():
    config = parse_npv_report_config('''<Analytic type="npv">
      <Parameter name="active" />
      <Parameter name="baseCurrency" />
      <Parameter name="outputFileName" />
      <Parameter name="additionalResults" />
    </Analytic>''')
    assert config.active is False
    assert config.base_currency is None
    assert config.output_file_name is None
    assert config.additional_results is False
    assert config.additional_results_report_precision == 6
    assert config.resolved_output_file_name == "npv.csv"


@pytest.mark.parametrize("bad", ["y", "Yes", "on", "2"])
def test_boolean_values_match_pinned_ore_parser(bad):
    with pytest.raises(NpvXmlError, match="unsupported ORE boolean"):
        parse_npv_report_config(
            f'<Analytic type="npv"><Parameter name="additionalResults">{bad}</Parameter></Analytic>'
        )


@pytest.mark.parametrize("precision", ["-1", "12.0", "six", "2147483648"])
def test_report_precision_rejects_non_native_unsigned_integer_forms(precision):
    with pytest.raises(NpvXmlError, match="nonnegative integer|native Integer range"):
        parse_npv_report_config(
            '<Analytic type="npv"><Parameter name="additionalResultsReportPrecision">'
            f'{precision}</Parameter></Analytic>'
        )


def test_report_precision_accepts_native_integer_spelling():
    config = parse_npv_report_config(
        '<Analytic type="npv"><Parameter name="additionalResultsReportPrecision">+12</Parameter></Analytic>'
    )
    assert config.additional_results_report_precision == 12


def test_duplicate_unknown_and_missing_npv_analytics_fail_closed():
    with pytest.raises(NpvXmlError, match="duplicate NPV parameter"):
        parse_npv_report_config('''<Analytic type="npv">
          <Parameter name="active">Y</Parameter><Parameter name="active">N</Parameter>
        </Analytic>''')
    with pytest.raises(NpvXmlError, match="unsupported NPV parameter"):
        parse_npv_report_config(
            '<Analytic type="npv"><Parameter name="includePastCashflows">Y</Parameter></Analytic>'
        )
    with pytest.raises(NpvXmlError, match="must contain text only"):
        parse_npv_report_config(
            '<Analytic type="npv"><Parameter name="active"><Value>Y</Value></Parameter></Analytic>'
        )
    with pytest.raises(NpvXmlError, match="exactly one NPV"):
        parse_npv_report_config('<ORE><Analytics><Analytic type="cashflow" /></Analytics></ORE>')
    with pytest.raises(NpvXmlError, match="exactly one NPV"):
        parse_npv_report_config('''<Analytics><Analytic type="npv"/><Analytic type="npv"/></Analytics>''')
    with pytest.raises(NpvXmlError, match="uppercase currency"):
        parse_npv_report_config(
            '<Analytic type="npv"><Parameter name="baseCurrency">eur</Parameter></Analytic>'
        )
