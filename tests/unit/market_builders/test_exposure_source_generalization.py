"""Configured source identity, including valid edits and alternate market currencies."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
from shutil import copy2
from hashlib import sha256
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs


INPUT = NATIVE_ROOT / 'Examples/Exposure/Input'


def _stage(tmp_path, case):
    source = INPUT / f"ore_{case}.xml"
    if not source.exists():
        pytest.skip("original source checkout unavailable")
    target = tmp_path / "CustomBook/Input"
    shared = tmp_path / "Input"
    target.mkdir(parents=True)
    shared.mkdir()
    entrypoint = target / "renamed.xml"
    copy2(source, entrypoint)
    for name in (f"portfolio_{case}.xml", "simulation_ccs.xml" if case == "ccs" else "simulation.xml"):
        copy2(INPUT / name, target / name)
    for name in ("curveconfig.xml", "conventions.xml", "market_20160205.txt", "calendaradjustment.xml", "todaysmarket.xml",
                 "fixings_20160205.txt", "pricingengine.xml", "currencies.xml"):
        copy2(INPUT.parent.parent / "Input" / name, shared / name)
    return entrypoint


def test_renamed_ccs_and_valid_changed_contract_seed_are_resolved(tmp_path):
    entrypoint = _stage(tmp_path, "ccs")
    original = assemble_exposure_market(entrypoint)
    portfolio = original.source_files["portfolioFile"]
    simulation = original.source_files["simulationFile"]
    portfolio.write_bytes(portfolio.read_bytes().replace(b"88312931.57", b"88312931.58", 1)
                          .replace(b"CPTY_A", b"CPTY_B"))
    root = ET.parse(simulation)
    seed = root.getroot().find("./Parameters/Seed")
    seed.text = str(int(seed.text) + 1)
    root.write(simulation)
    changed = assemble_exposure_market(entrypoint)
    assert changed.source_sha256["portfolioFile"] == sha256(portfolio.read_bytes()).hexdigest()
    assert changed.source_sha256["portfolioFile"] != original.source_sha256["portfolioFile"]
    assert changed.simulation_source.source_sha256 != original.simulation_source.source_sha256
    assert changed.ccs_calibration_market.source_sha256["simulationFile"] == changed.simulation_source.source_sha256
    assert not changed.roles["pricing"].missing
    book = compile_exposure_ccs(portfolio.read_bytes(), changed.source_files["conventionsFile"].read_bytes())
    assert all(contract.counterparty == "CPTY_B" for contract in book.contracts)
    with pytest.raises(ExposureMarketAssemblyError, match="source changed"):
        original.assert_sources_unchanged()


def test_alternate_currency_pair_and_role_from_source(tmp_path):
    entrypoint = _stage(tmp_path, "fx")
    source = entrypoint.parent / "portfolio_fx.xml"
    portfolio = ET.parse(source).getroot()
    first = next(trade for trade in portfolio.findall("Trade") if trade.findtext("TradeType") == "FxForward")
    for trade in list(portfolio):
        if trade is not first:
            portfolio.remove(trade)
    first.find("./FxForwardData/BoughtCurrency").text = "GBP"
    first.find("./FxForwardData/SoldCurrency").text = "USD"
    ET.ElementTree(portfolio).write(source)
    ore = ET.parse(entrypoint)
    ore.getroot().find("./Markets/Parameter[@name='pricing']").text = "collateral_inccy"
    ore.write(entrypoint)
    result = assemble_exposure_market(entrypoint)
    pricing = result.roles["pricing"]
    assert set(pricing.discount_curves) == {"GBP", "USD"}
    assert pricing.fx_spots["GBPUSD"] > 0
    assert pricing.local_to("GBP", "USD") == pytest.approx(pricing.fx_spots["GBPUSD"])
    assert pricing.local_to("USD", "GBP") * pricing.local_to("GBP", "USD") == pytest.approx(1.0)
    first.find("TradeType").text = "UnsupportedProduct"
    ET.ElementTree(portfolio).write(source)
    with pytest.raises(ExposureMarketAssemblyError, match="unsupported market product"):
        assemble_exposure_market(entrypoint)
