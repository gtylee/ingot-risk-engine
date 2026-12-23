"""Setup currency precedence through the user's ordinary ORE CLI entrypoint."""
from __future__ import annotations

import csv
from importlib import metadata
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

_distribution_version = metadata.version
metadata.version = lambda name: "0.0.0" if name == "ingot" else _distribution_version(name)
from ingot.cli import main


FIXTURE = Path(__file__).parents[1] / "fixtures/fx_gbp_usd/Input"


def _run(tmp_path: Path, name: str, setup_currency: str | None):
    case = tmp_path / name
    input_dir = case / "Input"
    shutil.copytree(FIXTURE, input_dir)
    ore = input_dir / "ore.xml"
    tree = ET.parse(ore)
    setup = tree.getroot().find("./Setup")
    assert setup is not None
    if setup_currency is not None:
        ET.SubElement(setup, "Parameter", name="baseCurrency").text = setup_currency
    tree.write(ore, encoding="utf-8", xml_declaration=True)
    assert main([str(ore)]) == 0
    with (case / "Output/npv.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_direct_fx_npv_cli_uses_setup_currency_over_conflicting_npv(tmp_path):
    npv_eur = _run(tmp_path, "npv_eur", None)
    setup_usd_npv_eur = _run(tmp_path, "setup_usd_npv_eur", "USD")

    assert npv_eur and setup_usd_npv_eur
    assert {row["BaseCurrency"] for row in npv_eur} == {"EUR"}
    assert {row["BaseCurrency"] for row in setup_usd_npv_eur} == {"USD"}
    # This fixture contains USD- and GBP-denominated FX forwards. Re-basing
    # the non-USD trade's PV changes the numeric report amount, not just its label.
    eur_by_trade = {row["#TradeId"]: row for row in npv_eur}
    usd_by_trade = {row["#TradeId"]: row for row in setup_usd_npv_eur}
    converted = [trade_id for trade_id, row in eur_by_trade.items()
                 if row["NpvCurrency"] != "USD"
                 and row["NPV(Base)"] != usd_by_trade[trade_id]["NPV(Base)"]]
    assert converted
