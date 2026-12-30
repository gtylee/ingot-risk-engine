from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.portfolio_file_list import read_portfolio_file_list
from ingot.adapters.ore_input import read_request
from ingot.adapters.market_data_file_list import read_market_data_file_list
from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability


def _portfolio(path: Path, trade_id: str, trade_type: str = "Swap") -> None:
    path.write_text(
        f'<Portfolio><Trade id="{trade_id}"><TradeType>{trade_type}</TradeType>'
        "</Trade></Portfolio>", encoding="utf-8")


def test_manifest_preserves_comma_semicolon_order_and_binds_exact_bytes(tmp_path: Path) -> None:
    first, second, third = (tmp_path / name for name in ("first.xml", "second.xml", "third.xml"))
    _portfolio(first, "A")
    _portfolio(second, "B")
    _portfolio(third, "C")

    manifest, root = read_portfolio_file_list(" first.xml ; second.xml, third.xml ", tmp_path)

    assert manifest.paths == (first.resolve(), second.resolve(), third.resolve())
    assert manifest.trade_ids == ("A", "B", "C")
    assert manifest.sha256 == tuple(sha256(path.read_bytes()).hexdigest()
                                    for path in (first, second, third))
    assert [row.get("id") for row in root.findall("./Trade")] == ["A", "B", "C"]


def test_market_manifest_preserves_order_and_rejects_a_bad_later_member(tmp_path: Path) -> None:
    (tmp_path / "first.txt").write_text("20160101 Q 1\n", encoding="utf-8")
    (tmp_path / "second.txt").write_text("20160101 Q 2\n", encoding="utf-8")
    manifest = read_market_data_file_list(" first.txt ; second.txt ", tmp_path)
    assert manifest.paths == ((tmp_path / "first.txt").resolve(),
                              (tmp_path / "second.txt").resolve())
    assert manifest.sha256 == (sha256((tmp_path / "first.txt").read_bytes()).hexdigest(),
                               sha256((tmp_path / "second.txt").read_bytes()).hexdigest())
    (tmp_path / "second.txt").unlink()
    with pytest.raises(FileNotFoundError):
        read_market_data_file_list("first.txt; second.txt", tmp_path)


def test_manifest_fails_closed_on_empty_missing_malformed_and_duplicate_later_member(
        tmp_path: Path) -> None:
    _portfolio(tmp_path / "first.xml", "A")
    _portfolio(tmp_path / "duplicate.xml", "A")
    (tmp_path / "malformed.xml").write_text("<Portfolio>", encoding="utf-8")
    cases = (
        ("first.xml;;duplicate.xml", ValueError, "empty file-list member"),
        ("first.xml;missing.xml", FileNotFoundError, "missing.xml"),
        ("first.xml;malformed.xml", ET.ParseError, None),
    )
    for configured, error, detail in cases:
        with pytest.raises(error) as caught:
            read_portfolio_file_list(configured, tmp_path)
        if detail:
            assert detail in str(caught.value)

    manifest, root = read_portfolio_file_list("first.xml;duplicate.xml", tmp_path)
    assert manifest.trade_ids == ("A",)
    assert manifest.duplicate_trade_ids == (("A", (tmp_path / "duplicate.xml").resolve()),)
    assert [row.get("id") for row in root.findall("./Trade")] == ["A"]


def test_read_request_uses_all_source_members_in_declared_trade_order(tmp_path: Path) -> None:
    fixture = Path(__file__).parents[2] / "fixtures" / "multi_swap" / "Input"
    input_dir = tmp_path / "Input"
    shutil.copytree(fixture, input_dir)
    first = input_dir / "portfolio_swap.xml"
    root = ET.parse(first)
    trades = root.getroot().findall("./Trade")
    second_root = ET.Element("Portfolio")
    second_trade = ET.fromstring(ET.tostring(trades[0]))
    second_trade.set("id", "ordered_second")
    second_root.append(second_trade)
    (input_dir / "second.xml").write_bytes(ET.tostring(second_root))
    ore = input_dir / "ore.xml"
    ore_root = ET.parse(ore)
    setting = ore_root.find("./Setup/Parameter[@name='portfolioFile']")
    assert setting is not None
    setting.text = " portfolio_swap.xml ; second.xml "
    ore.write_bytes(ET.tostring(ore_root.getroot()))

    request = read_request(ore)

    expected = tuple(row.get("id", "") for row in trades) + ("ordered_second",)
    assert tuple(trade.trade_id for trade in request.portfolio) == expected
    assert request.portfolio_sources is not None
    assert request.portfolio_sources.trade_ids == expected
    assert request.portfolio_sources.paths == (first.resolve(), (input_dir / "second.xml").resolve())
    subset = read_request(ore, trade_ids=("ordered_second",))
    assert tuple(trade.trade_id for trade in subset.portfolio) == ("ordered_second",)
    assert subset.portfolio_sources is not None

    (input_dir / "second.xml").write_text("<Portfolio/>", encoding="utf-8")
    with pytest.raises(ValueError, match="changed during request resolution"):
        request.validate_sources_current()

    (input_dir / "second.xml").write_text(
        ET.tostring(second_root, encoding="unicode"), encoding="utf-8")
    ore_root = ET.parse(ore)
    simulation = ore_root.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']")
    assert simulation is not None
    simulation.text = "Y"
    ore.write_bytes(ET.tostring(ore_root.getroot()))
    dispatch = dispatch_ore_capability(ore, root=ore_root.getroot())
    assert dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert "support ordinary NPV and cashflow" in (dispatch.error or "")


def test_manifest_does_not_allow_unrepresented_legal_netting_identity(tmp_path: Path) -> None:
    path = tmp_path / "book.xml"
    path.write_text(
        '<Portfolio><Trade id="A"><Envelope><NettingSetId>REAL</NettingSetId>'
        '<NettingSetDetails><NettingSetId>REAL</NettingSetId><LegalEntityId>BankOne</LegalEntityId>'
        '</NettingSetDetails></Envelope><TradeType>Swap</TradeType></Trade></Portfolio>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="qualified NettingSetDetails LegalEntityId"):
        read_portfolio_file_list(path.name, tmp_path)
