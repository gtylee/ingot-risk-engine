"""Public CLI coverage for the rates-only MarketRisk publication boundary."""
from pathlib import Path
import csv
import json
import shutil
from xml.etree import ElementTree as ET

from ingot.cli import main


def test_rates_only_cli_preserves_ordinary_bytes_and_respects_calibration_toggle(tmp_path):
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    examples = tmp_path / "Examples"
    shutil.copytree(fixtures / "ore_mpor_predecessor/Examples/Input", examples / "Input")
    inputs = examples / "MarketRisk/Input"
    shutil.copytree(fixtures / "ore_market_risk_credit", inputs)
    entry = inputs / "ore_sensi.xml"
    p = inputs / "portfolio_parsensi.xml"
    portfolio = ET.parse(p)
    for trade in list(portfolio.getroot()):
        if trade.get("id") != "SWAP_EUR":
            portfolio.getroot().remove(trade)
    assert len(portfolio.getroot()) == 1
    portfolio.write(p)
    baseline = entry.read_bytes()

    for name, risk_active, toggle, exit_code in (
        ("ordinary", "N", "N", 0), ("combined", "Y", "N", 0), ("default", "Y", None, 0)
    ):
        root = ET.fromstring(baseline)
        root.find("./Setup/Parameter[@name='outputPath']").text = f"Output/{name}"
        root.find("./Analytics/Analytic[@type='sensitivity']/Parameter[@name='active']").text = risk_active
        curves = root.find("./Analytics/Analytic[@type='curves']")
        curves.find("Parameter[@name='active']").text = "N"
        if toggle is not None:
            ET.SubElement(curves, "Parameter", name="outputTodaysMarketCalibration").text = toggle
        ET.ElementTree(root).write(entry)
        assert main([str(entry)]) == exit_code
        out = inputs.parent / "Output" / name
        if name == "ordinary":
            ordinary = {key: (out / key).read_bytes() for key in ("npv.csv", "flows.csv")}
            continue
        assert all((out / key).read_bytes() == value for key, value in ordinary.items())
        with (out / "sensitivity.csv").open() as f:
            assert len(list(csv.DictReader(f))) == 67
        with (out / "parsensitivity.csv").open() as f:
            assert len(list(csv.DictReader(f))) == 11
        manifest = json.loads((out / "ingot_original_report_manifest.json").read_text())
        assert manifest["complete"] == (toggle == "N")
        calibration = next(a for a in manifest["artifacts"] if a["name"] == "market_calibration")
        assert calibration["status"] == ("DEFERRED" if toggle is None else "NOT_REQUESTED")
        assert not list(out.glob("todaysmarketcalibration*.csv"))
        assert (out / "jacobi.csv").exists()
        for filename, count in (("scenario.csv", 1491), ("scenario_par_rates.csv", 80),
                                ("jacobi.csv", 869), ("jacobi_inverse.csv", 912),
                                ("sensitivity_config.csv", 436)):
            assert len((out / filename).read_text().splitlines()) == count + 1


def test_mixed_and_fx_requests_keep_the_existing_market_risk_owner(monkeypatch, tmp_path):
    from ingot.adapters.original_cli_source import _portfolio_types
    from ingot.adapters.report_inputs import market_risk_cli, market_risk_rates_only_cli
    from ingot.errors import UnsupportedInputError
    import pytest

    entry = tmp_path / "ore.xml"
    entry.write_text("<ORE/>")
    expected = object()
    monkeypatch.setattr(market_risk_cli, "build_market_risk_cli_reports", lambda _: expected)
    monkeypatch.setattr(_portfolio_types.__module__ + "._portfolio_types", lambda *_: ("swap", "fxforward"))
    assert market_risk_rates_only_cli.build_market_risk_reports(entry) is expected

    def missing_fx(_):
        raise UnsupportedInputError("missing FX spot quote")

    monkeypatch.setattr(market_risk_cli, "build_market_risk_cli_reports", missing_fx)
    monkeypatch.setattr(_portfolio_types.__module__ + "._portfolio_types", lambda *_: ("fxforward",))
    with pytest.raises(UnsupportedInputError, match="missing FX spot quote"):
        market_risk_rates_only_cli.build_market_risk_reports(entry)


def test_rates_closure_refuses_cross_selector_outside_selected_market(tmp_path):
    from types import SimpleNamespace
    from ingot.adapters.report_inputs.market_risk_rates_only_cli import _supported_rate_closure

    config = tmp_path / "sensitivity.xml"
    config.write_text("""
    <SensitivityAnalysis>
        <DiscountCurves><DiscountCurve ccy="EUR"/></DiscountCurves>
        <IndexCurves><IndexCurve index="EUR-EURIBOR-6M"/></IndexCurves>
        <CrossGammaFilter><Pair>DiscountCurve/EUR,FXSpot/EURUSD</Pair></CrossGammaFilter>
    </SensitivityAnalysis>
    """)
    shifts = [
        SimpleNamespace(key=SimpleNamespace(kind="DISCOUNT_CURVE", qualifier="EUR")),
        SimpleNamespace(key=SimpleNamespace(kind="INDEX_CURVE", qualifier="EUR-EURIBOR-6M")),
    ]
    assert not _supported_rate_closure(config, "EUR", shifts)
