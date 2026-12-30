"""Pinned ORE optional report controls must not disappear from typed manifests."""
from hashlib import sha256
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.exposure_fra_manifest import (
    build_original_exposure_fra_deterministic_manifest,
)
from ingot.adapters.report_inputs.exposure_fra_types import (
    COMPLETE, INACTIVE, UNSUPPORTED, ExposureFraAnalyticStatus, ExposureFraReportBundle,
    ExposureFraReportError,
)
from ingot.adapters.report_inputs.exposure_fx_manifest_coverage import append_fx_request_coverage
from ingot.adapters.report_inputs.exposure_fx_manifest_types import ExposureFxManifestError
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.ore_definitions.curves import CurvesRequest, UnsupportedCurvesReport

TRUE = ("Y", "YES", "TRUE", "True", "true", "1")
FALSE = ("N", "NO", "FALSE", "False", "false", "0")
OPTIONAL = (None, "")
INVALID = ("y", "Yes", "garbage")


def _request(value):
    root = ET.fromstring("""<ORE><Analytics>
      <Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic>
      <Analytic type="curves"><Parameter name="active">Y</Parameter></Analytic>
      <Analytic type="xva"><Parameter name="active">Y</Parameter></Analytic>
    </Analytics></ORE>""")
    for analytic, flags in (
        ("npv", ("additionalResults",)),
        ("curves", ("outputTodaysMarketCalibration",)),
        ("xva", ("exposureProfiles", "exposureProfilesByTrade", "cva")),
    ):
        node = root.find(f"./Analytics/Analytic[@type='{analytic}']")
        if value is not None:
            for flag in flags:
                ET.SubElement(node, "Parameter", name=flag).text = value
    return root


def _fra_manifest(tmp_path, value, *, override=None):
    root = _request(value)
    if override:
        analytic, field, token = override
        root.find(f"./Analytics/Analytic[@type='{analytic}']/Parameter[@name='{field}']").text = token
    raw = ET.tostring(root)
    source = tmp_path / "ore.xml"
    source.write_bytes(raw)
    bundle = ExposureFraReportBundle(
        sha256(raw).hexdigest(), {"market": "0" * 64},
        "1" * 64, {"npv.csv": "header\n", "curves.csv": "header\n"},
        (ExposureFraAnalyticStatus("npv", True, COMPLETE, "npv.csv", 0),
         ExposureFraAnalyticStatus("curves", True, COMPLETE, "curves.csv", 0),
         ExposureFraAnalyticStatus("xva", True, UNSUPPORTED, None, None, ("no xva",))),
    )
    return build_original_exposure_fra_deterministic_manifest(source, report_bundle=bundle)


@pytest.mark.parametrize("token", TRUE + FALSE + OPTIONAL)
def test_fra_manifest_uses_native_boolean_tokens_and_defaults(tmp_path, token):
    manifest = _fra_manifest(tmp_path, token)
    artifacts = {item.name: item for item in manifest.artifacts}
    assert set(manifest.reports) == {"npv.csv", "curves.csv"}
    assert manifest.reports["npv.csv"] == manifest.reports["curves.csv"] == "header\n"
    assert artifacts["additional_results"].status == (UNSUPPORTED if token in TRUE else INACTIVE)
    for name in ("market_calibration", "xva_exposure_profiles", "xva_exposure_profiles_by_trade", "xva_cva"):
        assert artifacts[name].status == (INACTIVE if token in FALSE else UNSUPPORTED)
        assert artifacts[name].requested == (token not in FALSE)
    assert not manifest.requested_artifacts_complete


@pytest.mark.parametrize("token", INVALID)
def test_fra_manifest_rejects_invalid_optional_flag(tmp_path, token):
    with pytest.raises(ExposureFraReportError, match="npv/additionalResults"):
        _fra_manifest(tmp_path, token)


@pytest.mark.parametrize("token", TRUE + FALSE + OPTIONAL)
def test_fx_failed_curve_inspection_preserves_calibration_request_and_xva_defaults(monkeypatch, token):
    # Isolate the real fallback: selected market report cannot be inspected,
    # but the native companion's effective flag does not stop being true.
    def unavailable(_):
        raise UnsupportedCurvesReport("unrepresented curve request")
    monkeypatch.setattr(
        "ingot.adapters.report_inputs.exposure_fx_manifest_coverage.inspect_original_curves_report",
        unavailable,
    )
    reports, statuses = {}, []
    append_fx_request_coverage(read_ore_report_request(_request(token)), None, reports, statuses)
    artifacts = {item.name: item for item in statuses}
    assert reports == {}
    assert artifacts["curves"].status == UNSUPPORTED
    for name in ("market_calibration", "xva_exposure_profiles", "xva_exposure_profiles_by_trade", "xva_cva"):
        assert artifacts[name].status == (INACTIVE if token in FALSE else UNSUPPORTED)
        assert artifacts[name].requested == (token not in FALSE)


@pytest.mark.parametrize("token", INVALID)
def test_fx_invalid_calibration_not_downgraded_to_unsupported_curve(monkeypatch, token):
    monkeypatch.setattr(
        "ingot.adapters.report_inputs.exposure_fx_manifest_coverage.inspect_original_curves_report",
        lambda _: pytest.fail("invalid optional flag must be rejected before curve inspection"))
    with pytest.raises(ExposureFxManifestError, match="curves/outputTodaysMarketCalibration"):
        append_fx_request_coverage(read_ore_report_request(_request(token)), None, {}, [])


@pytest.mark.parametrize("token", TRUE + FALSE + OPTIONAL)
def test_curves_request_uses_exact_native_optional_default(token):
    request = read_ore_report_request(_request(token)).by_name["curves"]
    assert CurvesRequest.from_parameters(request.parameters).output_todays_market_calibration == (
        token not in FALSE)


@pytest.mark.parametrize("token", INVALID)
def test_curves_request_refuses_non_native_tokens(token):
    request = read_ore_report_request(_request(token)).by_name["curves"]
    with pytest.raises(UnsupportedCurvesReport, match="curves/outputTodaysMarketCalibration"):
        CurvesRequest.from_parameters(request.parameters)


@pytest.mark.parametrize("capability", (
    "exposure_fra_deterministic", "exposure_fx_deterministic", "curvebuilding_fixed_float_ccs",
))
@pytest.mark.parametrize(("analytic", "field"), (
    ("npv", "additionalResults"), ("curves", "outputTodaysMarketCalibration"),
    ("xva", "exposureProfiles"), ("xva", "exposureProfilesByTrade"), ("xva", "cva"),
))
def test_cli_preflight_validates_each_optional_control_independently(capability, analytic, field):
    from ingot.adapters.report_inputs.ore_request import validate_original_deterministic_report_controls
    from ingot.reports.ore_request import OreReportRequestError

    root = _request("N")
    root.find(f"./Analytics/Analytic[@type='{analytic}']/Parameter[@name='{field}']").text = "garbage"
    with pytest.raises(OreReportRequestError, match=f"{analytic}/{field}"):
        validate_original_deterministic_report_controls(read_ore_report_request(root), capability)


@pytest.mark.parametrize("token", TRUE + FALSE + OPTIONAL)
def test_fixed_float_preflight_refuses_all_enabled_additional_results_only(token):
    from ingot.adapters.report_inputs.ore_request import validate_original_deterministic_report_controls
    from ingot.reports.ore_request import OreReportRequestError

    request = read_ore_report_request(_request(token))
    if token in TRUE:
        with pytest.raises(OreReportRequestError, match="additionalResults are outside"):
            validate_original_deterministic_report_controls(request, "curvebuilding_fixed_float_ccs")
    else:
        validate_original_deterministic_report_controls(request, "curvebuilding_fixed_float_ccs")


@pytest.mark.parametrize(("analytic", "field", "artifact"), (
    ("npv", "additionalResults", "additional_results"),
    ("curves", "outputTodaysMarketCalibration", "market_calibration"),
))
@pytest.mark.parametrize("token", ("true", "1"))
def test_fra_discriminating_alias_is_requested_without_other_aliased_controls(tmp_path, analytic,
                                                                          field, artifact, token):
    manifest = _fra_manifest(tmp_path, "N", override=(analytic, field, token))
    assert next(item for item in manifest.artifacts if item.name == artifact).status == UNSUPPORTED
