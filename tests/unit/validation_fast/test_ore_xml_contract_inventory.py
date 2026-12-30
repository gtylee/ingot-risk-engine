from xml.etree import ElementTree as ET
from scripts.ore_xml_contract_inventory import declarations, observed, route_inventory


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


def test_route_evidence_keeps_scope_and_unknown_default():
    parameters = [{"group": "setup", "name": "x"}, {"group": "npv", "name": "x"}]
    catalogue = {
        "ore_revision": "pin", "ingot_evidence_base": "commit",
        "routes": {"reader": "typed", "ordinary": "CLI"},
        "source_blobs": {"source": {"path": "ore.cpp", "git_blob": "hash"}},
        "evidence": [
            {"id": "positive", "route_id": "ordinary", "disposition": "applied",
             "selector": "x=A", "parameters": [["setup", "x"]], "source_refs": ["source"]},
            {"id": "negative", "route_id": "ordinary", "disposition": "refused",
             "selector": "x=B", "parameters": [["setup", "x"]], "source_refs": ["source"]},
            {"id": "nested", "route_id": "reader", "disposition": "applied",
             "selector": "nested XML not in top-level census", "parameters": [], "source_refs": []},
        ],
    }
    result = route_inventory(parameters, catalogue, "pin")
    assert result["default"] == "unassessed"
    assert parameters[0]["route_assessments"] == {
        "ordinary": {"applied": ["positive"], "refused": ["negative"]}}
    assert parameters[1]["route_assessments"] == {}
    assert result["evidence"] == catalogue["evidence"]
    other = [{"group": "setup", "name": "x"}]
    assert route_inventory(other, catalogue, "new")["evidence"] == []
    assert "route_assessments" not in other[0]
