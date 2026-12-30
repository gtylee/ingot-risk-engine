"""No zero placeholder can satisfy an active native XVA request."""
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs import exposure_linear_lgm_xva as linear
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    FUNDING_FIELDS, read_linear_xva_source_controls, requested_linear_adjustments,
    require_requested_adjustments_computed,
)
from ingot.errors import UnsupportedInputError


def _source(tmp_path, *, params=None, margin=False, initial_margin=False):
    values={"active":"Y","baseCurrency":"GBP","cva":"Y","csaFile":"netting.xml"}
    values.update(params or {})
    root=ET.Element("ORE");setup=ET.SubElement(root,"Setup")
    ET.SubElement(setup,"Parameter",name="inputPath").text="."
    analytics=ET.SubElement(root,"Analytics")
    xva=ET.SubElement(analytics,"Analytic",type="xva")
    for name,value in values.items():
        ET.SubElement(xva,"Parameter",name=name).text=value
    im=ET.SubElement(analytics,"Analytic",type="initialMargin")
    ET.SubElement(im,"Parameter",name="active").text="Y" if initial_margin else "N"
    source=tmp_path/"renamed.xml";ET.ElementTree(root).write(source)
    (tmp_path/"netting.xml").write_text(
        "<NettingSetDefinitions><NettingSet><NettingSetId>NS</NettingSetId>"
        "<ActiveCSAFlag>false</ActiveCSAFlag><CSADetails><ApplyInitialMargin>"+
        str(margin).lower()+"</ApplyInitialMargin></CSADetails></NettingSet></NettingSetDefinitions>")
    return source


@pytest.mark.parametrize("name",[
    "mva","kva","dim","colva","collateralFloor","dynamicCredit","creditMigration",
    "flipViewXVA","exerciseNextBreak","fullInitialCollateralisation","exposureProfilesUseCloseOutValues",
    "firstMporCollateralAdjustment","generateCorrelations","useXvaRunner",
])
@pytest.mark.parametrize("token",["Y","true"])
def test_unsupported_active_adjustment_preflight_before_any_model(tmp_path,monkeypatch,name,token):
    source=_source(tmp_path,params={name:token})
    monkeypatch.setattr(linear,"build_exposure_linear_calibrated_run",
                        lambda *a,**k:pytest.fail("unsupported source reached model calibration"))
    with pytest.raises(UnsupportedInputError,match=name):
        linear.build_original_exposure_linear_lgm_xva(source)


def test_active_cva_sensitivity_xml_is_resolved_for_source_adapter(tmp_path):
    source = _source(tmp_path, params={"cvaSensi": "Y", "cvaSensiGrid": "1Y,3Y,5Y,10Y"})
    controls = linear.read_linear_xva_source_controls(source)
    assert controls.params["cvaSensi"] == "Y"
    assert controls.params["cvaSensiGrid"] == "1Y,3Y,5Y,10Y"


def test_inactive_nolag_xva_sensitivity_base_uses_stickydate_default(tmp_path):
    source = _source(tmp_path, params={
        "active": "N", "calculationType": "NoLag",
    })
    root = ET.parse(source).getroot()
    analytic = ET.SubElement(root.find("Analytics"), "Analytic", type="xvaSensitivity")
    ET.SubElement(analytic, "Parameter", name="active").text = "Y"
    ET.ElementTree(root).write(source)
    controls = read_linear_xva_source_controls(source, allow_sensitivity_base=True)
    assert controls.params["calculationType"] == "NoLag"
    assert controls.params.get("mporCashFlowMode", "") == ""


@pytest.mark.parametrize("params,match",[
    ({"dva":"Y"},"selected own-credit"),
    ({"fva":"Y"},"lending and borrowing"),
    ({"fva":"N","fvaBorrowingCurve":"BORROW"},"lending and borrowing"),
    ({"dim":"perhaps"},"invalid source XVA boolean dim"),
    ({"deterministicInitialMarginFile":"margin.csv"},"margin/credit/output"),
    ({"allocationMethod":"RelativeFairValueNet"},"allocation method is unsupported"),
    ({"allocationMethod":"Marginal","marginalAllocationLimit":"0"},"positive finite limit"),
    ({"calculationType":"Asymmetric"},"unsupported source static credit"),
    ({"mporDays":"10"},"MPOR control"),
    ({"mporCashFlowMode":"BothPay"},"MPOR control"),
    ({"mporCashFlowMode":"NonePay"},"MPOR control"),
    ({"mporCashFlowMode":"WePay"},"MPOR control"),
    ({"mporCashFlowMode":"TheyPay"},"MPOR control"),
    ({"exposureProfilesByTrade":"N"},"disabled static exposure report"),
])
def test_named_or_semantic_controls_fail_closed(tmp_path,params,match):
    source=_source(tmp_path,params=params)
    with pytest.raises(UnsupportedInputError,match=match):
        read_linear_xva_source_controls(source)


def test_active_initial_margin_config_needs_supported_ledger(tmp_path):
    with pytest.raises(UnsupportedInputError,match="ApplyInitialMargin"):
        read_linear_xva_source_controls(_source(tmp_path,margin=True))
    with pytest.raises(UnsupportedInputError,match="initialMargin analytic"):
        read_linear_xva_source_controls(_source(tmp_path,initial_margin=True))


def test_native_name_driven_dva_and_funding_are_independent_of_request_flags(tmp_path):
    shared={"dvaName":"BANK","fvaBorrowingCurve":"BORROW","fvaLendingCurve":"LEND"}
    for token in ("N","Y"):
        controls=read_linear_xva_source_controls(_source(tmp_path,params={**shared,"dva":token,"fva":token}))
        requested=requested_linear_adjustments(controls.params)
        assert requested==(("CVA",) if token=="N" else ("CVA","DVA","FVA"))
        require_requested_adjustments_computed(requested,("CVA","DVA",*FUNDING_FIELDS))
    with pytest.raises(UnsupportedInputError,match="FVA"):
        require_requested_adjustments_computed(("CVA","FVA"),("CVA",))
    with pytest.raises(UnsupportedInputError,match="FVA"):
        require_requested_adjustments_computed(("CVA","FVA"),("CVA","FBA","FCA"))
    with pytest.raises(UnsupportedInputError,match="DVA"):
        require_requested_adjustments_computed(("CVA","DVA"),("CVA",))
    with pytest.raises(UnsupportedInputError,match="MVA"):
        require_requested_adjustments_computed(("CVA","MVA"),("CVA",))
    with pytest.raises(UnsupportedInputError,match="computed XVA adjustment fields"):
        require_requested_adjustments_computed(("CVA",),("CVA","MVA"))


def test_marginal_allocation_is_bounded_to_symmetric_method(tmp_path):
    controls = read_linear_xva_source_controls(_source(
        tmp_path, params={"allocationMethod":"Marginal", "calculationType":"Symmetric",
                          "marginalAllocationLimit":"125000"}))
    assert controls.params["allocationMethod"] == "Marginal"
    with pytest.raises(UnsupportedInputError, match="Symmetric XVA only"):
        read_linear_xva_source_controls(_source(
            tmp_path, params={"allocationMethod":"Marginal", "calculationType":"AsymmetricCVA"}))


def _active_source(tmp_path, *, params=None, mpor="2W", index="USD-FedFunds",
                   aggregation_index="USD-FedFunds", agg_currency="USD", sim_mpor="ActualDate"):
    """Complete scoped cross-currency source terms, no pricing required."""
    from hashlib import sha256
    from types import SimpleNamespace
    source = _source(tmp_path, params={"calculationType":"Symmetric", **(params or {})})
    (tmp_path/"netting.xml").write_text(f"""<NettingSetDefinitions>
      <NettingSet><NettingSetId>NS</NettingSetId><ActiveCSAFlag>true</ActiveCSAFlag><CSADetails>
      <Bilateral>Bilateral</Bilateral><CSACurrency>USD</CSACurrency><Index>{index}</Index>
      <ThresholdPay>20000</ThresholdPay><ThresholdReceive>10000</ThresholdReceive>
      <MinimumTransferAmountPay>1000</MinimumTransferAmountPay>
      <MinimumTransferAmountReceive>2000</MinimumTransferAmountReceive>
      <IndependentAmount><IndependentAmountHeld>0</IndependentAmountHeld>
      <IndependentAmountType>FIXED</IndependentAmountType></IndependentAmount>
      <MarginingFrequency><CallFrequency>1D</CallFrequency><PostFrequency>1D</PostFrequency></MarginingFrequency>
      <MarginPeriodOfRisk>{mpor}</MarginPeriodOfRisk>
      <CollateralCompoundingSpreadPay>0.0001</CollateralCompoundingSpreadPay>
      <CollateralCompoundingSpreadReceive>0.0002</CollateralCompoundingSpreadReceive>
      <EligibleCollaterals><Currencies><Currency>USD</Currency></Currencies></EligibleCollaterals>
      </CSADetails></NettingSet></NettingSetDefinitions>""")
    sim=tmp_path/"simulation.xml"
    sim.write_text(f"""<Simulation><Parameters><MporMode>{sim_mpor}</MporMode></Parameters>
     <Market><AggregationScenarioDataIndices><Index>{aggregation_index}</Index></AggregationScenarioDataIndices>
     <AggregationScenarioDataCurrencies><Currency>{agg_currency}</Currency></AggregationScenarioDataCurrencies>
     </Market></Simulation>""")
    assembly=SimpleNamespace(entrypoint=source,source_files={"simulationFile":sim},
        simulation_source=SimpleNamespace(source_sha256=sha256(sim.read_bytes()).hexdigest()),
        report_request=SimpleNamespace(base_currency="GBP"))
    return assembly, read_linear_xva_source_controls(source)


def test_active_source_uses_explicit_symmetric_csa_and_bothpay(tmp_path):
    from ingot.adapters.report_inputs.exposure_linear_active_csa import select_linear_active_terms
    assembly, controls = _active_source(tmp_path, params={"mporCashFlowMode":"BothPay"})
    terms = select_linear_active_terms(assembly, controls, {"NS":"CPTY"})
    assert set(terms)=={"NS"}
    assert terms["NS"].currency=="USD" and terms["NS"].remuneration_index=="USD-FedFunds"
    assert terms["NS"].margin_period_days==14
    assert terms["NS"].minimum_transfer_amount_pay==1000 and terms["NS"].minimum_transfer_amount_receive==2000
    with pytest.raises(UnsupportedInputError,match="selected active CSA"):
        select_linear_active_terms(assembly,controls,{})


def test_active_source_preserves_explicit_own_credit_and_funding_roles(tmp_path):
    from ingot.adapters.report_inputs.exposure_linear_active_csa import select_linear_active_terms
    assembly, controls = _active_source(tmp_path, params={
        "dva":"Y", "dvaName":"BANK", "fva":"Y",
        "fvaBorrowingCurve":"BORROW", "fvaLendingCurve":"LEND",
    })
    terms = select_linear_active_terms(assembly, controls, {"NS":"CPTY"})
    assert set(terms) == {"NS"}
    assert controls.params["dvaName"] == "BANK"
    assert controls.params["fvaBorrowingCurve"] == "BORROW"


@pytest.mark.parametrize(("kwargs","reason"), [
    ({"params":{"calculationType":""}},"unsupported source static credit"),
    ({"params":{"collateralBalancesFile":"opening.csv"}},"opening collateral"),
    ({"aggregation_index":"USD-SOFR"},"missing the selected CSA index or FX"),
    ({"agg_currency":"EUR"},"missing the selected CSA index or FX"),
    ({"sim_mpor":"CloseOutDate"},"ActualDate depth-one"),
])
def test_active_linear_guard_rejects_unrepresented_source_terms(tmp_path, kwargs, reason):
    from ingot.adapters.report_inputs.exposure_linear_active_csa import select_linear_active_terms
    with pytest.raises(UnsupportedInputError,match=reason):
        assembly, controls = _active_source(tmp_path,**kwargs)
        select_linear_active_terms(assembly,controls,{"NS":"CPTY"})


def test_active_linear_terms_bind_captured_csa_and_simulation_digests(tmp_path):
    from ingot.adapters.report_inputs.exposure_linear_active_csa import select_linear_active_terms
    assembly, controls = _active_source(tmp_path)
    sim=assembly.source_files["simulationFile"]
    sim.write_text(sim.read_text()+"\n")
    with pytest.raises(UnsupportedInputError,match="simulation source changed"):
        select_linear_active_terms(assembly,controls,{"NS":"CPTY"})
    controls.csa_path.write_text(controls.csa_path.read_text()+"\n")
    with pytest.raises(UnsupportedInputError,match="CSA source changed"):
        select_linear_active_terms(assembly,controls,{"NS":"CPTY"})

@pytest.mark.parametrize("mode", ("Symmetric", "AsymmetricCVA", "AsymmetricDVA"))
def test_active_linear_zero_mpor_and_default_cube_modes(tmp_path, mode):
    from ingot.adapters.report_inputs.exposure_linear_active_csa import select_linear_active_terms
    assembly, controls = _active_source(tmp_path, mpor="0W", params={"calculationType": mode})
    terms = select_linear_active_terms(assembly, controls, {"NS": "CPTY"})
    assert terms["NS"].margin_period_days == 0


def _split_discount_assembly(*, simulation_reference="Yield/GBP/SONIA",
                             available=True, classic_active=False):
    from types import SimpleNamespace
    import QuantLib as ql
    from ingot.market_types import ResolvedMarketRole, ResolvedObjectMapping

    def role(name, reference):
        values = {"GBP": reference} if reference else {}
        mapping = ResolvedObjectMapping("DiscountingCurves", name, values,
                                        {currency: name for currency in values})
        return SimpleNamespace(selector=ResolvedMarketRole(
            name, name, name, {"DiscountingCurves": mapping}))

    asof = ql.Date(12, 12, 2026)
    pricing_curve = ql.FlatForward(asof, 0.04, ql.Actual365Fixed())
    simulation_curve = ql.FlatForward(asof, 0.03, ql.Actual365Fixed())
    curves = {"Yield/GBP/GBP6M": pricing_curve}
    if available and simulation_reference:
        curves[simulation_reference] = simulation_curve
    return SimpleNamespace(
        roles={"pricing": role("pricing", "Yield/GBP/GBP6M"),
               "simulation": role("simulation", simulation_reference)},
        available_curves=curves, ccs_calibration_market=None,
        report_request=SimpleNamespace(active_by_name={"xvaSensitivity": True} if classic_active else {}),
    )


def test_split_discount_uses_selected_simulation_curve():
    assembly = _split_discount_assembly()
    reference, curve = linear._resolve_xva_report_discount(
        assembly, base="GBP", params={"cva": "Y"},
        active_csa=False, allow_sensitivity_base=False)
    assert reference == "Yield/GBP/SONIA"
    assert curve is assembly.available_curves[reference]


def test_nested_cva_sensitivity_split_discount_uses_selected_simulation_curve():
    assembly = _split_discount_assembly()
    reference, curve = linear._resolve_xva_report_discount(
        assembly, base="GBP", params={"cva": "Y", "cvaSensi": "Y"},
        active_csa=False, allow_sensitivity_base=False)
    assert reference == "Yield/GBP/SONIA"
    assert curve is assembly.available_curves[reference]


@pytest.mark.parametrize("params,active_csa,sensitivity_base,classic_active,reason", (
    ({"fvaBorrowingCurve": "BORROW", "fvaLendingCurve": "LEND"}, False, False, False, "funding"),
    ({"fva": "Y"}, False, False, False, "funding"),
    ({}, True, False, False, "active CSA"),
    ({}, False, True, False, "XVA sensitivity"),
    ({}, False, False, True, "XVA sensitivity"),
))
def test_split_discount_unsupported_combinations_are_explicit(
    params, active_csa, sensitivity_base, classic_active, reason,
):
    assembly = _split_discount_assembly(classic_active=classic_active)
    with pytest.raises(UnsupportedInputError, match=rf"split pricing/simulation GBP.*unsupported for {reason}"):
        linear._resolve_xva_report_discount(
            assembly, base="GBP", params={"cva": "Y", **params},
            active_csa=active_csa, allow_sensitivity_base=sensitivity_base)


@pytest.mark.parametrize("reference,available,reason", (
    ("", True, "simulation role has no GBP base discount curve"),
    ("Yield/GBP/SONIA", False, "simulation GBP base discount curve unavailable"),
))
def test_split_discount_missing_simulation_curve_is_explicit(reference, available, reason):
    assembly = _split_discount_assembly(simulation_reference=reference, available=available)
    with pytest.raises(UnsupportedInputError, match=reason):
        linear._resolve_xva_report_discount(
            assembly, base="GBP", params={"cva": "Y"},
            active_csa=False, allow_sensitivity_base=False)


@pytest.mark.parametrize("token,expected", [("Y", True), ("true", True), ("N", False), ("", False)])
def test_native_cube_precision_control_is_explicit(tmp_path, token, expected):
    controls = read_linear_xva_source_controls(_source(
        tmp_path, params={"useDoublePrecisionCubes": token}))
    assert controls.double_precision_cubes is expected


@pytest.mark.parametrize("extra", [
    {"calculationType": "NoLag", "mporCashFlowMode": "NonePay"},
    {"allocationMethod": "Marginal"}, {"cvaSensi": "Y"}, {"cptyCubeFile": "cpty.csv.gz"},
    {"nettingSetCubeFile": "other-net.csv.gz"},
])
def test_double_cube_other_economics_fail_closed_before_model(tmp_path, extra):
    with pytest.raises(UnsupportedInputError, match="useDoublePrecisionCubes"):
        read_linear_xva_source_controls(_source(
            tmp_path, params={"useDoublePrecisionCubes": "Y", **extra}))


def test_double_cube_rejects_invalid_boolean(tmp_path):
    with pytest.raises(UnsupportedInputError, match="invalid source XVA boolean useDoublePrecisionCubes"):
        read_linear_xva_source_controls(_source(
            tmp_path, params={"useDoublePrecisionCubes": "sometimes"}))


@pytest.mark.parametrize("name,token", [
    ("storeSurvivalProbabilities", "Y"), ("storeFlows", "Y"), ("storeCreditStateNPVs", "2"),
    ("storeExerciseValues", "Y"), ("storeSensis", "Y"), ("cubeNpvOverlay", "Y"),
    ("allowPartialScenarios", "Y"), ("scenarioFile", "externally-supplied.csv"),
    ("amc", "Y"), ("amcCg", "Full"),
])
def test_double_cube_rejects_extra_simulation_modes_before_model(tmp_path, monkeypatch, name, token):
    source = _source(tmp_path, params={"useDoublePrecisionCubes": "Y"})
    tree = ET.parse(source)
    simulation = ET.SubElement(tree.find("Analytics"), "Analytic", type="simulation")
    ET.SubElement(simulation, "Parameter", name="active").text = "Y"
    ET.SubElement(simulation, "Parameter", name="baseCurrency").text = "GBP"
    ET.SubElement(simulation, "Parameter", name=name).text = token
    tree.write(source)
    monkeypatch.setattr(linear, "build_exposure_linear_calibrated_run",
                        lambda *args, **kwargs: pytest.fail("unsupported source reached model calibration"))
    with pytest.raises(UnsupportedInputError, match=f"useDoublePrecisionCubes.*{name}"):
        linear.build_original_exposure_linear_lgm_xva(source)
    tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='useDoublePrecisionCubes']").text = "N"
    tree.write(source)
    assert not read_linear_xva_source_controls(source).double_precision_cubes


@pytest.mark.parametrize("explicit,setup,npv,incompatible", [
    ("GBP", "GBP", "GBP", None), ("USD", "GBP", "GBP", "simulation"),
    ("GBP", "USD", "GBP", "native pricing"), ("GBP", "GBP", "USD", "source NPV"),
    ("", "GBP", "GBP", None), ("", "USD", "GBP", "simulation"),
    ("", "GBP", "USD", "source NPV"), ("", "", "GBP", None),
    ("", "", "USD", "simulation"), ("", "", "", "simulation"),
])
def test_double_cube_requires_a_coherent_native_base(tmp_path, explicit, setup, npv, incompatible):
    source = _source(tmp_path, params={"useDoublePrecisionCubes": "Y"})
    tree = ET.parse(source)
    setup_node = tree.getroot().find("Setup")
    ET.SubElement(setup_node, "Parameter", name="baseCurrency").text = setup
    analytics = tree.find("Analytics")
    npv_node = ET.SubElement(analytics, "Analytic", type="npv")
    ET.SubElement(npv_node, "Parameter", name="baseCurrency").text = npv
    simulation = ET.SubElement(analytics, "Analytic", type="simulation")
    ET.SubElement(simulation, "Parameter", name="active").text = "Y"
    ET.SubElement(simulation, "Parameter", name="baseCurrency").text = explicit
    ET.SubElement(simulation, "Parameter", name="storeExerciseValues").text = "N"
    ET.SubElement(simulation, "Parameter", name="storeSensis").text = "N"
    ET.SubElement(simulation, "Parameter", name="amcCg").text = "Disabled"
    tree.write(source)
    if incompatible is None:
        assert read_linear_xva_source_controls(source).double_precision_cubes
    else:
        with pytest.raises(UnsupportedInputError, match=f"requires {incompatible} baseCurrency.*to match XVA baseCurrency"):
            read_linear_xva_source_controls(source)


def test_double_cube_cli_dispatch_cannot_fall_back_to_unrelated_analytics(tmp_path):
    from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability

    source = _source(tmp_path, params={"useDoublePrecisionCubes": "Y"})
    result = dispatch_ore_capability(source)
    assert result.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert "useDoublePrecisionCubes" in result.error
