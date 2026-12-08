"""Source exercise reports cannot hide changed index/coupon assumptions."""
from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions, validate_standard_index_source_files
from ingot.adapters.report_inputs.exposure_exercise_ordinary import build_pricing_market_exercise_reports
from ingot.adapters.scenario_inputs import exposure_linear_calibrated as linear
from ingot.adapters.scenario_inputs.trade_coterminal_calibration import fit_trade_coterminal


def _assembly(tmp_path, *, setup="", override=""):
    entrypoint = tmp_path / "ore.xml"
    conventions = tmp_path / "conventions.xml"
    entrypoint.write_text(f"<ORE><Setup>{setup}</Setup></ORE>")
    conventions.write_text(f"<Conventions>{override}</Conventions>")
    return SimpleNamespace(
        entrypoint=entrypoint, source_files={"conventionsFile":conventions},
        source_sha256={"oreXml":sha256(entrypoint.read_bytes()).hexdigest(),
                       "conventionsFile":sha256(conventions.read_bytes()).hexdigest()},
        product_types=("Swaption",), assert_sources_unchanged=lambda: None)


# Source override from the independent review's valid altered ORE contract,
# using an explicit day count, calendar and zero index settlement lag.
_OVERRIDE = """<IborIndex><Id>EUR-EURIBOR-3M</Id>
<FixingCalendar>TARGET</FixingCalendar><DayCounter>A365F</DayCounter>
<SettlementDays>0</SettlementDays><BusinessDayConvention>MF</BusinessDayConvention>
<EndOfMonth>true</EndOfMonth></IborIndex>"""


@pytest.mark.parametrize("setup", ["", '<Parameter name="useAtParCouponsCurves">Y</Parameter>'
    '<Parameter name="useAtParCouponsTrades">true</Parameter>'])
def test_explicit_or_default_supported_coupon_mode(tmp_path, setup):
    validate_standard_index_conventions(_assembly(tmp_path,setup=setup),lane="exercise lane")


@pytest.mark.parametrize("setup,override,error", [
    ("", _OVERRIDE, "explicit IborIndex overrides"),
    ("", "<OvernightIndex><Id>USD-FedFunds</Id></OvernightIndex>", "explicit OvernightIndex overrides"),
    ('<Parameter name="useAtParCouponsCurves">N</Parameter>', "", "useAtParCouponsCurves=N"),
    ('<Parameter name="useAtParCouponsTrades">false</Parameter>', "", "useAtParCouponsTrades=N"),
    ('<Parameter name="useAtParCouponsTrades">invalid</Parameter>', "", "unsupported useAtParCouponsTrades"),
    ('<Parameter name="useAtParCouponsCurves">Y</Parameter>'
     '<Parameter name="useAtParCouponsCurves">Y</Parameter>', "", "duplicate useAtParCouponsCurves"),
])
def test_all_exercise_entrypoints_reject_unrepresented_source(tmp_path, monkeypatch, setup, override, error):
    assembly = _assembly(tmp_path, setup=setup, override=override)
    monkeypatch.setattr(linear,"assemble_exposure_market",lambda *a,**k: assembly)
    monkeypatch.setattr(linear,"build_exposure_ccs_calibration_market",
                        lambda *a,**k: pytest.fail("unsupported source reached calibration"))
    with pytest.raises(ValueError,match=error):
        linear.build_exposure_linear_calibrated_run(assembly.entrypoint)
    with pytest.raises(ValueError,match=error):
        build_pricing_market_exercise_reports(assembly)
    with pytest.raises(ValueError,match=error):
        fit_trade_coterminal(assembly,None,None,None,(),kappa=0.03,horizon_ratio=0.5,
                             solver_factory=lambda *a: None)


def test_valid_changed_source_after_resolution_is_rejected(tmp_path):
    assembly = _assembly(tmp_path)
    path = assembly.source_files["conventionsFile"]
    root = ET.parse(path)
    root.getroot().append(ET.fromstring(_OVERRIDE))
    root.write(path)
    with pytest.raises(ValueError,match="conventions source changed"):
        validate_standard_index_conventions(assembly,lane="exercise lane")



def test_generic_file_guard_rejects_explicit_overnight_override(tmp_path):
    assembly=_assembly(tmp_path,override="<OvernightIndex><Id>GBP-SONIA</Id></OvernightIndex>")
    with pytest.raises(ValueError,match="mixed swap lane.*explicit OvernightIndex overrides.*GBP-SONIA"):
        validate_standard_index_source_files(
            assembly.entrypoint,assembly.source_files["conventionsFile"],
            entrypoint_sha256=assembly.source_sha256["oreXml"],
            conventions_sha256=assembly.source_sha256["conventionsFile"],
            lane="mixed swap lane")


@pytest.mark.parametrize("override,error",[
    (_OVERRIDE,"explicit IborIndex overrides"),
    ("<OvernightIndex><Id>USD-FedFunds</Id></OvernightIndex>","explicit OvernightIndex overrides"),
])
def test_fra_ordinary_and_calibrated_routes_reject_unrepresented_index_definitions(tmp_path,monkeypatch,override,error):
    from ingot.adapters.scenario_inputs import exposure_fra_diagnostic as fra
    assembly=_assembly(tmp_path,override=override)
    assembly.product_types=("ForwardRateAgreement","Swap")
    monkeypatch.setattr(fra,"assemble_exposure_market",lambda *a,**k:assembly)
    monkeypatch.setattr(linear,"assemble_exposure_market",lambda *a,**k:assembly)
    monkeypatch.setattr(linear,"build_exposure_ccs_calibration_market",
                        lambda *a,**k:pytest.fail("unsupported source reached calibration"))
    with pytest.raises(ValueError,match=error):
        fra.price_exposure_fra_overnight_portfolio(assembly.entrypoint)
    with pytest.raises(ValueError,match=error):
        linear.build_exposure_linear_calibrated_run(assembly.entrypoint)
