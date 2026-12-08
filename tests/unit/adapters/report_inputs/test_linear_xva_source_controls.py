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
    root=ET.Element("ORE");analytics=ET.SubElement(root,"Analytics")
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
    "mva","kva","dim","colva","collateralFloor","dynamicCredit","cvaSensi","creditMigration",
    "flipViewXVA","exerciseNextBreak","fullInitialCollateralisation","exposureProfilesUseCloseOutValues",
    "firstMporCollateralAdjustment","generateCorrelations","useXvaRunner","useDoublePrecisionCubes",
])
@pytest.mark.parametrize("token",["Y","true"])
def test_unsupported_active_adjustment_preflight_before_any_model(tmp_path,monkeypatch,name,token):
    source=_source(tmp_path,params={name:token})
    monkeypatch.setattr(linear,"build_exposure_linear_calibrated_run",
                        lambda *a,**k:pytest.fail("unsupported source reached model calibration"))
    with pytest.raises(UnsupportedInputError,match=name):
        linear.build_original_exposure_linear_lgm_xva(source)


@pytest.mark.parametrize("params,match",[
    ({"dva":"Y"},"selected own-credit"),
    ({"fva":"Y"},"lending and borrowing"),
    ({"fva":"N","fvaBorrowingCurve":"BORROW"},"lending and borrowing"),
    ({"dim":"perhaps"},"invalid source XVA boolean dim"),
    ({"deterministicInitialMarginFile":"margin.csv"},"margin/credit/output"),
    ({"allocationMethod":"Marginal"},"unsupported source static credit"),
    ({"calculationType":"Asymmetric"},"unsupported source static credit"),
    ({"mporDays":"10"},"MPOR control"),
    ({"mporCashFlowMode":"BothPay"},"MPOR control"),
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
