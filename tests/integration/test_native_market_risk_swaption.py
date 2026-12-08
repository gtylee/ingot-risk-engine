"""Independent opt-in fresh native pricing, scenario, zero/par swaption risk oracle."""

from tests.fixtures.test_source_roots import ORE_GIT_ROOT
import os
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.market_risk_swaptions import reprice_market_risk_swaptions
from tests.unit.sensitivity.test_market_risk_swaptions import compare_rows

SOURCE = ORE_GIT_ROOT


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh native comparison is opt-in")
def test_original_swaption_source_against_fresh_independent_native(tmp_path):
    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"))).resolve()
    if not executable.is_file() or not (SOURCE / "Examples/MarketRisk/Input").is_dir():
        pytest.skip("native executable or original input unavailable")
    ingot_examples = tmp_path / "ingot/Examples"
    shutil.copytree(SOURCE / "Examples/Input", ingot_examples / "Input")
    shutil.copytree(SOURCE / "Examples/MarketRisk/Input", ingot_examples / "MarketRisk/Input")
    native_examples = tmp_path / "native/Examples"
    shutil.copytree(ingot_examples, native_examples)
    native_case = native_examples / "MarketRisk"
    portfolio = native_case / "Input/portfolio_parsensi.xml"
    tree = ET.parse(portfolio)
    for row in tree.getroot().findall("./Trade"):
        if row.get("id") != "SWAPTION":
            tree.getroot().remove(row)
    tree.write(portfolio, encoding="utf-8", xml_declaration=True)
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case,
                   capture_output=True, text=True, check=True, timeout=120)
    ingot_case = ingot_examples / "MarketRisk"
    assert not (ingot_case / "Output").exists()
    assert not (ingot_case / "ExpectedOutput").exists()
    valuation = reprice_market_risk_swaptions(ingot_case / "Input/ore_sensi.xml")
    compare_rows(valuation, native_case / "Output/Sensi", par=True)
