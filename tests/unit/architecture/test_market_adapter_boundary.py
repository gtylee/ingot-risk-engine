"""Guard the source-adapter boundary around numerical market operations."""
from __future__ import annotations

import ast
from pathlib import Path

import ingot.market as market


ROOT = Path(__file__).resolve().parents[3]
MARKET = ROOT / "src" / "ingot" / "market"


def test_market_numerical_modules_do_not_import_source_adapters() -> None:
    imports: list[str] = []
    for path in MARKET.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
    assert not [name for name in imports if name.startswith("ingot.adapters")]


def test_raw_market_loader_and_source_facade_live_only_in_adapters() -> None:
    assert not (MARKET / "snapshot.py").exists()
    assert not hasattr(market, "compile_cashflows")
    assert not hasattr(market, "load_market_snapshot")
