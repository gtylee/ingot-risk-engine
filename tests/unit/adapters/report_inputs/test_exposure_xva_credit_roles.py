"""Sensitivity guards require resolved references for selected obligors."""
from types import SimpleNamespace

import pytest

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.report_inputs.exposure_xva_credit_roles import require_shared_sensitivity_credit
from ingot.errors import UnsupportedInputError


@pytest.fixture
def assembly_for(tmp_path):
    market = tmp_path / "todaysmarket.xml"
    market.write_text("""<TodaysMarket>
      <Configuration id="default"><DefaultCurvesId>default</DefaultCurvesId></Configuration>
      <Configuration id="alias"><DefaultCurvesId>alias</DefaultCurvesId></Configuration>
      <Configuration id="split"><DefaultCurvesId>split</DefaultCurvesId></Configuration>
      <DefaultCurves id="default">
        <DefaultCurve name="CP">Default/GBP/CP</DefaultCurve>
        <DefaultCurve name="OWN">Default/GBP/OWN</DefaultCurve>
      </DefaultCurves>
      <DefaultCurves id="alias">
        <DefaultCurve name="CP">Default/GBP/CP</DefaultCurve>
        <DefaultCurve name="OTHER">Default/GBP/OTHER</DefaultCurve>
        <DefaultCurve name="OWN">Default/GBP/OWN_ALT</DefaultCurve>
      </DefaultCurves>
      <DefaultCurves id="split">
        <DefaultCurve name="CP">Default/GBP/CP_ALT</DefaultCurve>
      </DefaultCurves>
    </TodaysMarket>""")

    def make(pricing, simulation):
        return SimpleNamespace(
            roles={role: SimpleNamespace(selector=resolve_pricing_configuration(market, config))
                   for role, config in (("pricing", pricing), ("simulation", simulation))},
            source_files={"marketConfigFile": market},
        )

    return make


@pytest.mark.parametrize("analytic", ("xvaSensitivity", "cvaSensi"))
def test_shared_obligor_reference_accepts_different_config_ids(assembly_for, analytic):
    # An unrelated obligor's change must not block the selected counterparty.
    require_shared_sensitivity_credit(assembly_for("default", "alias"), ("CP",), analytic=analytic)


def test_classic_accepts_split_own_credit_when_both_roles_are_mapped(assembly_for):
    require_shared_sensitivity_credit(assembly_for("default", "alias"), ("CP", "OWN"),
                                      analytic="xvaSensitivity")


def test_nested_cva_role_inputs_are_resolved_by_its_default_market_binding(assembly_for):
    require_shared_sensitivity_credit(assembly_for("split", "split"), ("CP",), analytic="cvaSensi")


def test_missing_selected_obligor_is_explicit(assembly_for):
    with pytest.raises(UnsupportedInputError, match=r"xvaSensitivity.*MISSING.*pricing=unmapped, simulation=unmapped"):
        require_shared_sensitivity_credit(assembly_for("default", "alias"), ("MISSING",),
                                          analytic="xvaSensitivity")
