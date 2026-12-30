"""Source netting groups and obligors are independent portfolio axes."""
from hashlib import sha256
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs import exposure_ccs_xva_source as adapter
from ingot.errors import UnsupportedInputError


@pytest.fixture
def source(tmp_path, monkeypatch):
    entrypoint = tmp_path / "ore.xml"
    entrypoint.write_text("""<ORE><Setup><Parameter name="inputPath">.</Parameter></Setup><Analytics><Analytic type="xva">
      <Parameter name="active">Y</Parameter><Parameter name="baseCurrency">GBP</Parameter>
      <Parameter name="cva">Y</Parameter><Parameter name="exposureProfiles">Y</Parameter>
      <Parameter name="exposureProfilesByTrade">Y</Parameter><Parameter name="csaFile">netting.xml</Parameter>
    </Analytic></Analytics></ORE>""")
    definitions = tmp_path / "netting.xml"
    root = ET.Element("NettingSetDefinitions")
    for net in ("first", "second", "third"):
        node = ET.SubElement(root, "NettingSet")
        ET.SubElement(node, "NettingSetId").text = net
        ET.SubElement(node, "ActiveCSAFlag").text = "false"
        details = ET.SubElement(node, "CSADetails")
        ET.SubElement(details, "CSACurrency").text = "GBP"
        ET.SubElement(details, "MarginPeriodOfRisk").text = "0W"
    ET.ElementTree(root).write(definitions)
    book = SimpleNamespace(bindings={
        "a": ("counterparty-x", "first"), "b": ("counterparty-x", "second"),
        "c": ("counterparty-y", "third"), "d": ("counterparty-x", "first"),
    })
    monkeypatch.setattr(adapter, "compile_exposure_swap_portfolio", lambda assembly: book)
    assembly = SimpleNamespace(entrypoint=entrypoint, product_types=("Swap",),
                               report_request=SimpleNamespace(base_currency="GBP"))
    return assembly, book, definitions


def test_source_distinguishes_netting_sets_even_when_they_share_counterparty(source):
    assembly, book, definitions = source
    selected = adapter.source_netting_contract(assembly)
    assert selected.counterparty_by_netting_set == {
        "first": "counterparty-x", "second": "counterparty-x", "third": "counterparty-y"}
    assert selected.book is book
    assert selected.sha256 == sha256(definitions.read_bytes()).hexdigest()


def test_source_rejects_conflicting_counterparties_in_same_netting_set(source):
    assembly, book, _ = source
    book.bindings["d"] = ("counterparty-y", "first")
    with pytest.raises(UnsupportedInputError, match="cannot mix counterparties"):
        adapter.source_netting_contract(assembly)


def test_source_rejects_missing_net_definition(source):
    assembly, book, _ = source
    book.bindings["d"] = ("counterparty-x", "not-defined")
    with pytest.raises(UnsupportedInputError, match="netting set is not defined"):
        adapter.source_netting_contract(assembly)


def test_named_native_own_credit_is_preserved_with_disabled_dva_flag(source):
    assembly, _, _ = source
    root=ET.parse(assembly.entrypoint)
    analytic=root.getroot().find("./Analytics/Analytic")
    ET.SubElement(analytic,"Parameter",name="dva").text="N"
    ET.SubElement(analytic,"Parameter",name="fva").text="N"
    ET.SubElement(analytic,"Parameter",name="dvaName").text="own-name"
    root.write(assembly.entrypoint)
    assert adapter.source_netting_contract(assembly).params["dvaName"] == "own-name"


@pytest.mark.parametrize("name,value",[("fvaBorrowingCurve","borrow"),("fvaLendingCurve","lend")])
def test_named_funding_requires_both_roles_even_with_disabled_flag(source,name,value):
    assembly, _, _ = source
    root=ET.parse(assembly.entrypoint)
    analytic=root.getroot().find("./Analytics/Analytic")
    ET.SubElement(analytic,"Parameter",name="dva").text="N"
    ET.SubElement(analytic,"Parameter",name="fva").text="N"
    ET.SubElement(analytic,"Parameter",name=name).text=value
    root.write(assembly.entrypoint)
    with pytest.raises(UnsupportedInputError,match="both configured lending and borrowing"):
        adapter.source_netting_contract(assembly)


def test_inactive_csa_terms_do_not_change_unsecured_netting_identity(source):
    assembly, book, definitions = source
    root = ET.parse(definitions)
    for node, currency, index in zip(root.findall("./NettingSet"),
                                    ("USD", "JPY", "CHF"),
                                    ("USD-FedFunds", "JPY-TONAR", "CHF-SARON")):
        node.find("./CSADetails/CSACurrency").text = currency
        ET.SubElement(node.find("./CSADetails"), "Index").text = index
    root.write(definitions)
    selected = adapter.source_netting_contract(assembly)
    assert selected.book is book
    assert selected.counterparty_by_netting_set == {
        "first": "counterparty-x", "second": "counterparty-x", "third": "counterparty-y"}
    assert selected.sha256 == sha256(definitions.read_bytes()).hexdigest()
    root.find("./NettingSet/ActiveCSAFlag").text = "true"
    root.write(definitions)
    with pytest.raises(UnsupportedInputError, match="unsupported active CCS CSA calculationType"):
        adapter.source_netting_contract(assembly)


@pytest.mark.parametrize("flag", ["dim", "cvaSensi", "exerciseNextBreak", "flipViewXVA",
                                   "fullInitialCollateralisation", "exposureProfilesUseCloseOutValues",
                                   "useDoublePrecisionCubes"])
def test_source_rejects_unsupported_economic_analytic_mutations(source, flag):
    assembly, _, _ = source
    root = ET.parse(assembly.entrypoint)
    ET.SubElement(root.find("./Analytics/Analytic"), "Parameter", name=flag).text = "Y"
    root.write(assembly.entrypoint)
    with pytest.raises(UnsupportedInputError, match="unsupported CCS XVA"):
        adapter.source_netting_contract(assembly)


@pytest.mark.parametrize("flag", ["ApplyInitialMargin", "CalculateIMAmount", "CalculateVMAmount"])
def test_source_rejects_active_csa_margin_control_mutations(source, flag):
    assembly, _, definitions = source
    analytic = ET.parse(assembly.entrypoint)
    ET.SubElement(analytic.find("./Analytics/Analytic"), "Parameter", name="calculationType").text = "Symmetric"
    analytic.write(assembly.entrypoint)
    root = ET.parse(definitions)
    node = root.find("./NettingSet")
    node.find("ActiveCSAFlag").text = "true"
    ET.SubElement(node.find("CSADetails"), flag).text = "true"
    root.write(definitions)
    with pytest.raises(UnsupportedInputError, match=flag):
        adapter.source_netting_contract(assembly)


@pytest.mark.parametrize("flag,value", [
    ("firstMporCollateralAdjustment", "Y"),
    ("firstMporCollateralAdjustment", "true"),
    ("writeIndividualExposureReports", "N"),
    ("writeIndividualExposureReports", "false"),
])
def test_source_rejects_unsupported_mpor_or_individual_publication_mutations(source, flag, value):
    assembly, _, _ = source
    root = ET.parse(assembly.entrypoint)
    ET.SubElement(root.find("./Analytics/Analytic"), "Parameter", name=flag).text = value
    root.write(assembly.entrypoint)
    with pytest.raises(UnsupportedInputError, match=flag):
        adapter.source_netting_contract(assembly)

@pytest.mark.parametrize("field,value", [
    ("creditMigration", "Y"), ("generateCorrelations", "true"),
    ("deterministicInitialMarginFile", "im.xml"),
    ("creditMigrationConfig", "migration.xml"),
    ("correlationInputFile", "correlation.csv"),
])
def test_source_rejects_unsupported_margin_credit_controls(source, field, value):
    assembly, _, _ = source
    root = ET.parse(assembly.entrypoint)
    ET.SubElement(root.find("./Analytics/Analytic"), "Parameter", name=field).text = value
    root.write(assembly.entrypoint)
    with pytest.raises(UnsupportedInputError, match=field):
        adapter.source_netting_contract(assembly)


@pytest.mark.parametrize("value", ["Y", "true", "", None])
def test_source_rejects_enabled_or_ambiguous_initial_margin_analytic(source, value):
    assembly, _, _ = source
    root = ET.parse(assembly.entrypoint)
    analytic = ET.SubElement(root.find("./Analytics"), "Analytic", type="initialMargin")
    if value is not None:
        ET.SubElement(analytic, "Parameter", name="active").text = value
    root.write(assembly.entrypoint)
    with pytest.raises(UnsupportedInputError, match="initialMargin"):
        adapter.source_netting_contract(assembly)


@pytest.mark.parametrize("token", ["Y", "YES", "TRUE", "True", "true", "1"])
def test_native_cva_true_tokens(source, token):
    assembly, _, _ = source
    root = ET.parse(assembly.entrypoint)
    root.find(".//Parameter[@name='cva']").text = token
    root.write(assembly.entrypoint)
    assert adapter.source_netting_contract(assembly).params["cva"] == "Y"


@pytest.mark.parametrize("token", ["yes", "y", "TrUe", "N", "false", "0"])
def test_native_cva_invalid_or_disabled(source, token):
    assembly, _, _ = source
    root = ET.parse(assembly.entrypoint)
    root.find(".//Parameter[@name='cva']").text = token
    root.write(assembly.entrypoint)
    with pytest.raises(UnsupportedInputError, match="cva|CVA"):
        adapter.source_netting_contract(assembly)


@pytest.mark.parametrize("mode", ["absent", "empty", "ignored"])
def test_inactive_csa_details_are_not_consumed(source, mode):
    assembly, _, definitions = source
    root = ET.parse(definitions)
    for node in root.findall("./NettingSet"):
        details = node.find("./CSADetails")
        if mode == "absent":
            node.remove(details)
        elif mode == "empty":
            details.clear()
        else:
            details.find("MarginPeriodOfRisk").text = "2W"
        node.find("ActiveCSAFlag").text = "N"
    root.write(definitions)
    assert not adapter.source_netting_contract(assembly).active_terms
    node = root.find("./NettingSet")
    node.find("ActiveCSAFlag").text = "Y"
    root.write(definitions)
    with pytest.raises(UnsupportedInputError):
        adapter.source_netting_contract(assembly)


def test_configured_input_directory_binds_csa_not_xml_neighbour(source):
    assembly, _, definitions = source
    path = definitions.parent / "inputs"
    path.mkdir()
    intended = path / definitions.name
    intended.write_bytes(definitions.read_bytes())
    definitions.write_text("<NettingSetDefinitions/>")
    tree = ET.parse(assembly.entrypoint)
    tree.find("./Setup/Parameter[@name='inputPath']").text = "inputs"
    tree.write(assembly.entrypoint)
    contract = adapter.source_netting_contract(assembly)
    assert contract.path == intended
    assert contract.sha256 == sha256(intended.read_bytes()).hexdigest()
    intended.unlink()
    with pytest.raises(UnsupportedInputError, match="configured Setup inputPath"):
        adapter.source_netting_contract(assembly)


@pytest.mark.parametrize("saved", [False, True])
def test_minimal_nested_active_contract_resolves_default_economics(source, saved):
    assembly, _, definitions = source
    settings = ET.parse(assembly.entrypoint)
    ET.SubElement(settings.find("./Analytics/Analytic"), "Parameter", name="calculationType").text = (
        "NoLag" if saved else "Symmetric")
    settings.write(assembly.entrypoint)

    tree = ET.parse(definitions)
    first = tree.find("./NettingSet")
    first.find("./NettingSetId").text = "DECOY"
    identity = ET.SubElement(first, "NettingSetDetails")
    ET.SubElement(identity, "NettingSetId").text = "first"
    first.find("./ActiveCSAFlag").text = "true"
    details = first.find("./CSADetails")
    details.remove(details.find("./MarginPeriodOfRisk"))
    ET.SubElement(details, "Index").text = "GBP-SONIA"
    eligible = ET.SubElement(ET.SubElement(details, "EligibleCollaterals"), "Currencies")
    ET.SubElement(eligible, "Currency").text = "GBP"
    tree.write(definitions)

    simulation = definitions.parent / "simulation.xml"
    simulation.write_text("<Simulation><Market><AggregationScenarioDataIndices><Index>GBP-SONIA</Index>"
                          "</AggregationScenarioDataIndices></Market></Simulation>")
    assembly.source_files = {"simulationFile": simulation}
    terms = adapter.source_netting_contract(assembly, saved_cube_consumer=saved).active_terms["first"]
    assert terms.margin_period_of_risk == "2W"
    assert terms.call_frequency == terms.post_frequency == "1D"
    assert terms.independent_amount_type == "FIXED" and not terms.independent_amount_held
    assert terms.threshold_pay == terms.threshold_receive == 0
    assert terms.minimum_transfer_amount_pay == terms.minimum_transfer_amount_receive == 0
