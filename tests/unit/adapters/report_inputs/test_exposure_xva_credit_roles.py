"""Sensitivity guards require resolved references for selected obligors."""
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.report_inputs.exposure_xva_credit_roles import require_sensitivity_credit_mappings
from ingot.errors import UnsupportedInputError


_ROLES = ("pricing", "simulation")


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
        <DefaultCurve name="DEFAULT_ONLY">Default/GBP/DEFAULT_ONLY</DefaultCurve>
      </DefaultCurves>
      <DefaultCurves id="alias">
        <DefaultCurve name="CP">Default/GBP/CP</DefaultCurve>
        <DefaultCurve name="OTHER">Default/GBP/OTHER</DefaultCurve>
        <DefaultCurve name="OWN">Default/GBP/OWN_ALT</DefaultCurve>
      </DefaultCurves>
      <DefaultCurves id="split">
        <DefaultCurve name="CP">Default/GBP/CP_ALT</DefaultCurve>
        <DefaultCurve name="SPLIT_ONLY">Default/GBP/SPLIT_ONLY</DefaultCurve>
      </DefaultCurves>
    </TodaysMarket>""")

    def make(pricing, simulation):
        run = ET.Element("ORE")
        markets = ET.SubElement(run, "Markets")
        ET.SubElement(markets, "Parameter", name="pricing").text = pricing
        ET.SubElement(markets, "Parameter", name="simulation").text = simulation
        return SimpleNamespace(
            roles={role: SimpleNamespace(selector=selector)
                   for role, selector in resolve_market_roles(run, market).items()},
            source_files={"marketConfigFile": market},
        )

    return make


def test_shared_obligor_reference_accepts_different_config_ids(assembly_for):
    # An unrelated obligor's change must not block the selected counterparty.
    require_sensitivity_credit_mappings(assembly_for("default", "alias"), ("CP",), market_roles=_ROLES)


def test_classic_accepts_split_own_credit_when_both_roles_are_mapped(assembly_for):
    require_sensitivity_credit_mappings(assembly_for("default", "alias"), ("CP", "OWN"), market_roles=_ROLES)


def test_per_object_default_fallback_supplies_an_unoverridden_obligor(assembly_for):
    assembly = assembly_for("split", "alias")
    for role in _ROLES:
        mapping = assembly.roles[role].selector.objects["DefaultCurves"]
        assert mapping.selected_id in {"split", "alias"}
        assert mapping.source_ids["DEFAULT_ONLY"] == "default"
    require_sensitivity_credit_mappings(assembly, ("DEFAULT_ONLY",), market_roles=_ROLES)


@pytest.mark.parametrize(("pricing", "simulation", "missing"), [
    ("split", "alias", "simulation"),
    ("alias", "split", "pricing"),
])
def test_one_analytic_role_cannot_use_its_peers_only_mapping(assembly_for, pricing, simulation, missing):
    with pytest.raises(UnsupportedInputError, match=rf"xvaSensitivity.*SPLIT_ONLY.*{missing}=unmapped"):
        require_sensitivity_credit_mappings(assembly_for(pricing, simulation), ("SPLIT_ONLY",), market_roles=_ROLES)


def test_missing_selected_obligor_is_explicit(assembly_for):
    with pytest.raises(UnsupportedInputError, match=r"xvaSensitivity.*MISSING.*pricing=unmapped, simulation=unmapped"):
        require_sensitivity_credit_mappings(assembly_for("default", "alias"), ("MISSING",), market_roles=_ROLES)
