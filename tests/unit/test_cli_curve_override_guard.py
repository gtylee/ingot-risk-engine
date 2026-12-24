from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_setup_overrides import reject_unsupported_setup_overrides


def test_curve_override_guard_allows_absent_and_blank_values():
    reject_unsupported_setup_overrides(ET.fromstring("<ORE><Setup/></ORE>"))
    reject_unsupported_setup_overrides(ET.fromstring(
        "<ORE><Setup><Parameter name='curveConfigOverride'>  </Parameter></Setup></ORE>"))


def test_curve_override_guard_rejects_active_override():
    root = ET.fromstring(
        "<ORE><Setup><Parameter name='curveConfigOverride'>curve-override.xml</Parameter>"
        "</Setup></ORE>")
    with pytest.raises(ValueError, match="curveConfigOverride.*not applied by Ingot"):
        reject_unsupported_setup_overrides(root)


def test_curve_override_guard_rejects_duplicate_override_parameters():
    root = ET.fromstring(
        "<ORE><Setup><Parameter name='curveConfigOverride'>a.xml</Parameter>"
        "<Parameter name='curveConfigOverride'>b.xml</Parameter></Setup></ORE>")
    with pytest.raises(ValueError, match="duplicate ORE Setup parameter: curveConfigOverride"):
        reject_unsupported_setup_overrides(root)


def test_conventions_override_guard_rejects_active_override():
    root = ET.fromstring(
        "<ORE><Setup><Parameter name='conventionsOverride'>conventions-override.xml</Parameter>"
        "</Setup></ORE>")
    with pytest.raises(ValueError, match="conventionsOverride.*not applied by Ingot"):
        reject_unsupported_setup_overrides(root)


def test_reference_data_override_guard_allows_absent_and_blank_values():
    reject_unsupported_setup_overrides(ET.fromstring("<ORE><Setup/></ORE>"))
    reject_unsupported_setup_overrides(ET.fromstring(
        "<ORE><Setup><Parameter name='referenceDataOverride'>  </Parameter></Setup></ORE>"))


@pytest.mark.parametrize("value", ["references.xml", "missing-references.xml"])
def test_reference_data_override_guard_rejects_active_override(value):
    root = ET.fromstring(
        f"<ORE><Setup><Parameter name='referenceDataOverride'>{value}</Parameter>"
        "</Setup></ORE>")
    with pytest.raises(ValueError, match="referenceDataOverride.*not applied by Ingot"):
        reject_unsupported_setup_overrides(root)


def test_reference_data_override_guard_rejects_duplicate_override_parameters():
    root = ET.fromstring(
        "<ORE><Setup><Parameter name='referenceDataOverride'>a.xml</Parameter>"
        "<Parameter name='referenceDataOverride'>b.xml</Parameter></Setup></ORE>")
    with pytest.raises(ValueError, match="duplicate ORE Setup parameter: referenceDataOverride"):
        reject_unsupported_setup_overrides(root)
