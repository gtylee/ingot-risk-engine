"""Pin the native dry-run flag boundary before publishing financial sensitivity."""
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

from ingot.cli import main


def test_market_risk_dryrun_fails_before_replacing_reports(tmp_path, capsys):
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    examples = tmp_path / "Examples"
    shutil.copytree(fixtures / "ore_mpor_predecessor/Examples/Input", examples / "Input")
    case = examples / "MarketRisk"
    inputs = case / "Input"
    shutil.copytree(fixtures / "ore_market_risk_credit", inputs)
    portfolio_path = inputs / "portfolio_parsensi.xml"
    portfolio = ET.parse(portfolio_path)
    for trade in list(portfolio.getroot()):
        if trade.get("id") != "SWAP_EUR":
            portfolio.getroot().remove(trade)
    assert len(portfolio.getroot()) == 1
    portfolio.write(portfolio_path)
    entry = inputs / "ore_sensi.xml"
    config = ET.parse(entry)
    output = case / "Output/Sensi"

    def files():
        return {path.relative_to(output): path.read_bytes()
                for path in output.rglob("*") if path.is_file()}

    # A true flag on a fresh output path must not create a generation.
    flag = ET.Element("Parameter", name="dryRun")
    flag.text = "true"
    config.find("Setup").append(flag)
    config.write(entry)
    assert main([str(entry)]) == 255
    assert "Setup/dryRun" in capsys.readouterr().out
    assert not output.exists()

    config.find("Setup").remove(flag)
    config.write(entry)
    assert main([str(entry)]) == 0
    capsys.readouterr()
    omitted = files()
    assert (Path("sensitivity.csv") in omitted
            and Path("ingot_original_report_manifest.json") in omitted)

    flag.text = "false"
    config.find("Setup").append(flag)
    config.write(entry)
    assert main([str(entry)]) == 0
    capsys.readouterr()
    explicit_false = files()
    assert explicit_false.keys() == omitted.keys()
    assert {p: b for p, b in explicit_false.items() if p.suffix == ".csv"} == {
        p: b for p, b in omitted.items() if p.suffix == ".csv"}

    # A true flag must not replace even the prior log or coverage manifest.
    flag.text = "Y"
    config.write(entry)
    assert main([str(entry)]) == 255
    assert "Setup/dryRun is not supported for active sensitivity" in capsys.readouterr().out
    assert files() == explicit_false


def test_dryrun_guard_does_not_claim_inactive_sensitivity():
    from ingot.adapters.ore_setup_overrides import reject_unsupported_setup_overrides

    root = ET.fromstring("""
      <ORE><Setup><Parameter name="dryRun">TRUE</Parameter></Setup>
      <Analytics><Analytic type="sensitivity"><Parameter name="active">N</Parameter>
      </Analytic></Analytics></ORE>
    """)
    reject_unsupported_setup_overrides(root)
