from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.original_cli_source import _portfolio_types
from ingot.adapters.ore_input import read_request
from ingot.adapters.portfolio_file_list import read_portfolio_file_list
from ingot.cli import main
from ingot.errors import UnsupportedInputError


@pytest.fixture
def case(tmp_path: Path):
    fixture = Path(__file__).parents[2] / "fixtures" / "multi_swap" / "Input"
    input_dir = tmp_path / "Input"
    shutil.copytree(fixture, input_dir)
    ore = input_dir / "ore.xml"
    root = ET.parse(ore).getroot()
    reference = root.find("./Setup/Parameter[@name='portfolioFile']")
    assert reference is not None and reference.text
    return ore, root, reference, input_dir / reference.text


def test_duplicate_family_is_visible_only_for_single_file(case):
    ore, root, reference, first = case
    portfolio = ET.parse(first).getroot()
    original = first.read_bytes()
    trade = portfolio.find("./Trade")
    assert trade is not None and trade.get("id")
    trade_id = trade.get("id")
    duplicate = deepcopy(trade)
    duplicate.find("TradeType").text = "UnsupportedDuplicate"
    portfolio.append(duplicate)
    first.write_bytes(ET.tostring(portfolio))

    assert _portfolio_types(ore, root)[-1] == "unsupportedduplicate"
    with pytest.raises(UnsupportedInputError, match="duplicate trade identifiers"):
        read_request(ore, trade_ids=(trade_id,))
    with pytest.raises(UnsupportedInputError, match="unsupported trade type 'unsupportedduplicate'"):
        read_request(ore)

    first.write_bytes(original)
    second = first.with_name("duplicate.xml")
    combined = ET.Element("Portfolio")
    combined.append(duplicate)
    second.write_bytes(ET.tostring(combined))
    reference.text = f"{first.name};{second.name}"
    ore.write_bytes(ET.tostring(root))
    assert set(_portfolio_types(ore, root)) == {"swap"}
    with pytest.warns(RuntimeWarning, match="first occurrence retained"):
        request = read_request(ore, trade_ids=(trade_id,))
    assert tuple(trade.trade_id for trade in request.portfolio) == (trade_id,)
    assert request.portfolio_sources.duplicate_trade_ids == ((trade_id, second),)

    second.write_bytes(b"<Portfolio/>")
    with pytest.raises(ValueError, match="portfolio source changed during request resolution"):
        request.validate_sources_current()


def test_invalid_portfolio_keeps_published_generation(case):
    ore, _, _, first = case
    assert main([str(ore)]) == 0
    output = ore.parent.parent / "Output"
    previous = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    assert "npv.csv" in previous
    first.write_bytes(b"<Portfolio><Trade><TradeType>Swap</TradeType></Trade></Portfolio>")
    assert main([str(ore)]) != 0
    assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous


def test_single_file_routing_and_typed_read_reuse_bound_tree(case, monkeypatch):
    ore, root, _, first = case
    parse = ET.parse

    def reject_reopen(source, *args, **kwargs):
        assert not isinstance(source, (str, Path)) or Path(source) != first
        return parse(source, *args, **kwargs)

    monkeypatch.setattr(ET, "parse", reject_reopen)
    assert set(_portfolio_types(ore, root)) == {"swap"}
    request = read_request(ore)
    assert request.portfolio and request.portfolio_sources is None


def test_single_file_source_changed_after_binding_is_rejected(case, monkeypatch):
    import ingot.adapters.ore_input as ore_input

    ore, _, _, first = case

    def mutate_after_binding(configured, input_dir):
        result = read_portfolio_file_list(configured, input_dir)
        first.write_bytes(first.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(ore_input, "read_portfolio_file_list", mutate_after_binding)
    with pytest.raises(UnsupportedInputError, match="portfolio source changed during request resolution"):
        read_request(ore)
