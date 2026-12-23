from xml.etree import ElementTree as ET
from scripts.ore_xml_contract_inventory import declarations, observed


def test_enum_declarations_keep_type_scopes_and_ignore_documentation():
    xsd = ET.fromstring('<schema xmlns="http://www.w3.org/2001/XMLSchema">'
        '<simpleType name="X"><restriction base="string"><enumeration value="A"/></restriction></simpleType>'
        '<simpleType name="Y"><restriction base="string"><enumeration value="A"/></restriction></simpleType>'
        '<annotation><documentation>other</documentation></annotation></schema>')
    keys = [k for k,_ in declarations(xsd)]
    assert len([k for k in keys if "enumeration[A]" in k]) == 2
    assert not any("annotation" in k for k in keys)


def test_observations_keep_parameter_names_scoped_to_analytic():
    root = ET.fromstring('<ORE><Setup><Parameter name="x"/></Setup><Analytics>'
        '<Analytic type="npv"><Parameter name="x"/></Analytic></Analytics></ORE>')
    assert list(observed(root)) == [("setup","x"),("npv","x")]
