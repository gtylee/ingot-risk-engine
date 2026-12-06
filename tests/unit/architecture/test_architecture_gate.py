from __future__ import annotations

from datetime import date
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[3]
ARCH_DIR = ROOT / "scripts/architecture"
sys.path.insert(0, str(ARCH_DIR))
_SPEC = importlib.util.spec_from_file_location(
    "ingot_architecture_gate", ARCH_DIR / "check_architecture.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_GATE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _GATE
_SPEC.loader.exec_module(_GATE)



def _write_module(root: Path, dotted: str, source: str = "") -> Path:
    parts = dotted.split(".")
    directory = root / "src"
    for part in parts[:-1]:
        directory /= part
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").touch(exist_ok=True)
    path = directory / f"{parts[-1]}.py"
    path.write_text(source, encoding="utf-8")
    return path


def _findings(root: Path, rule: str | None = None):
    found = _GATE.scan(root)
    return [finding for finding in found if rule is None or finding.rule == rule]


def test_core_boundary_graph_finds_direct_and_transitive_edges_but_skips_type_only(tmp_path):
    _write_module(tmp_path, "ingot.domain.model", """
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ingot.adapters.reader import Request
from ingot.market.service import run
""")
    _write_module(tmp_path, "ingot.market.service", "from ingot.adapters.reader import Request\n")
    _write_module(tmp_path, "ingot.adapters.reader", "class Request: pass\n")

    found = _findings(tmp_path)
    direct = [f for f in found if f.rule == "core-boundary-direct"]
    transitive = [f for f in found if f.rule == "core-boundary-transitive"]
    assert [(f.module, f.subject) for f in direct] == [
        ("ingot.market.service", "adapter: ingot.market.service -> ingot.adapters.reader")
    ]
    assert len(transitive) == 1
    assert transitive[0].module == "ingot.domain"
    assert "ingot.domain.model -> ingot.market.service -> ingot.adapters.reader" in transitive[0].subject
    assert not any(f.module == "ingot.domain.model" and "TYPE_CHECKING" in f.subject for f in found)


def test_runtime_cycle_ignores_type_checking_and_detects_runtime_mutation(tmp_path):
    alpha = _write_module(tmp_path, "ingot.domain.alpha", """
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ingot.domain.beta import Beta
""")
    _write_module(tmp_path, "ingot.domain.beta", "from ingot.domain.alpha import Alpha\n")
    assert _findings(tmp_path, "runtime-import-cycle") == []

    alpha.write_text("from ingot.domain.beta import Beta\n", encoding="utf-8")
    cycles = _findings(tmp_path, "runtime-import-cycle")
    assert len(cycles) == 1
    assert cycles[0].subject == "ingot.domain.alpha <-> ingot.domain.beta"


def test_private_forwarding_facade_is_detected_and_removed_when_it_has_behavior(tmp_path):
    facade = _write_module(tmp_path, "ingot.domain._old", "from ingot.domain.model import Model\n")
    _write_module(tmp_path, "ingot.domain.model", "class Model: pass\n")
    found = _findings(tmp_path, "private-forwarding-facade")
    assert [(f.module, f.subject) for f in found] == [
        ("ingot.domain._old", "ingot.domain.model")
    ]

    facade.write_text("from ingot.domain.model import Model\n\ndef build():\n    return Model()\n",
                      encoding="utf-8")
    assert _findings(tmp_path, "private-forwarding-facade") == []


def test_currency_relabel_and_alternate_ids_are_not_blanket_denied(tmp_path):
    source = """
from dataclasses import dataclass
@dataclass(frozen=True)
class MarketRequest:
    base_currency: str
    currency_discount_curves: dict[str, str]
    index_forward_curves: dict[str, str]
    conventions: dict[str, str]
request = MarketRequest(
    "EUR",
    {"EUR": "discount-eur-alt-a", "GBP": "discount-gbp-independent-b"},
    {"USD-SOFR": "forward-usd-curve-custom"},
    {"USD-SOFR": "registry-sofr-override"},
)
"""
    path = _write_module(tmp_path, "ingot.domain.market_request", source)
    assert _findings(tmp_path) == []

    relabelled = source.replace("EUR", "CAD").replace("discount-eur-alt-a", "discount-cad-alt-a")
    path.write_text(relabelled, encoding="utf-8")
    assert _findings(tmp_path) == []


def test_currency_defaults_are_flagged_but_registry_literals_are_allowed(tmp_path):
    _write_module(tmp_path, "ingot.products.pricing", 'def price(currency: str = "EUR"): return currency\n')
    _write_module(tmp_path, "ingot.conventions.registry", 'CURRENCIES = {"EUR": "TARGET", "GBP": "UK"}\n')
    defaults = _findings(tmp_path, "currency-default")
    assert [(f.module, f.subject) for f in defaults] == [("ingot.products.pricing", "currency=EUR")]


def test_currency_or_fallback_is_detected(tmp_path):
    _write_module(tmp_path, "ingot.products.pricing",
                  'def price(request): return request.base_currency or "EUR"\n')
    defaults = _findings(tmp_path, "currency-default")
    assert [(f.subject, f.line) for f in defaults] == [("currency_fallback=EUR", 1)]


def test_direct_example_identifiers_and_input_paths_are_detected(tmp_path):
    _write_module(tmp_path, "ingot.products.pricing", '''
TRADE = "Swap_20y"
CURVE = "EUR1D"
SOURCE = "ORE/Examples/Input/portfolio.xml"
GENERIC_CURRENCY = "EUR"
''')
    refs = _findings(tmp_path, "direct-example-reference")
    assert {f.subject for f in refs} == {"Swap_20y", "EUR1D", "ORE/Examples/Input/portfolio.xml"}


def test_module_limit_is_strictly_greater_than_twenty_kib(tmp_path):
    exact = _write_module(tmp_path, "ingot.domain.exact", "#" + "x" * (_GATE.LIMIT_BYTES - 2) + "\n")
    over = _write_module(tmp_path, "ingot.domain.over", "#" + "x" * (_GATE.LIMIT_BYTES - 1) + "\n")
    findings = _findings(tmp_path, "module-over-20kb")
    assert [f.module for f in findings] == ["ingot.domain.over"]
    assert exact.stat().st_size == _GATE.LIMIT_BYTES
    assert over.stat().st_size == _GATE.LIMIT_BYTES + 1


def test_baseline_rejects_wildcards(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"version": 1, "findings": [{
        "rule": "core-boundary-direct", "module": "ingot.*", "subject": "adapter: any",
        "reason": "too broad",
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="wildcards are not allowed"):
        _GATE._read_baseline(baseline)


def test_existing_typed_interfaces_keep_currency_curve_and_convention_identity_clear():
    # These existing contracts carry configured identities as data. Changing
    # the currencies or curve names does not change what each role selects.
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from ingot.domain.context import ValuationContext
        from ingot.market_types import MarketSnapshot
        from ingot.conventions.indices import resolve_index

        context = ValuationContext(date(2025, 2, 3), "CHF")
        snapshot = MarketSnapshot(
            context.asof,
            context.base_currency,
            {},
            {},
            {"CHF": "collateral-CHF-custom-a", "GBP": "discount-GBP-independent-b"},
            {"USD-SOFR": "projection-USD-SOFR-custom-c"},
            {},
        )
        assert context.base_currency == "CHF"
        assert dict(snapshot.currency_discount_curves) == {
            "CHF": "collateral-CHF-custom-a", "GBP": "discount-GBP-independent-b"
        }
        assert dict(snapshot.index_forward_curves) == {
            "USD-SOFR": "projection-USD-SOFR-custom-c"
        }

        sofr = resolve_index("USD-SOFR")
        sonia = resolve_index("GBP-SONIA")
        assert (sofr.name, sofr.currency, sofr.overnight) == ("USD-SOFR", "USD", True)
        assert (sonia.name, sonia.currency, sonia.overnight) == ("GBP-SONIA", "GBP", True)
    finally:
        sys.path.remove(str(ROOT / "src"))


def test_integrated_tree_keeps_new_architecture_findings_out_of_baseline():
    baseline = ROOT / "scripts/architecture/baseline.json"
    findings, new, stale = _GATE.evaluate(ROOT, baseline)
    assert stale == []
    data = json.loads(baseline.read_text(encoding="utf-8"))
    baseline_keys = {(item["rule"], item["module"], item["subject"])
                     for item in data["findings"]}
    expected_new = {
        ("core-boundary-direct", "ingot.calibration.minimal_setup.gbp",
         "adapter: ingot.calibration.minimal_setup.gbp -> ingot.adapters.model_inputs.minimal_setup"),
        ("core-boundary-direct", "ingot.calibration.minimal_setup.joint",
         "adapter: ingot.calibration.minimal_setup.joint -> ingot.adapters.model_inputs.minimal_setup"),
        ("core-boundary-direct", "ingot.market_builders.exposure_assembly",
         "XML reader/definition: ingot.market_builders.exposure_assembly -> ingot.ore_definitions.curves"),
        ("core-boundary-direct", "ingot.market_builders.exposure_assembly",
         "adapter: ingot.market_builders.exposure_assembly -> ingot.adapters.product_inputs.raw_capfloor"),
        ("core-boundary-direct", "ingot.market_builders.exposure_assembly",
         "adapter: ingot.market_builders.exposure_assembly -> ingot.adapters.product_inputs.raw_capfloor_cubic"),
        ("core-boundary-direct", "ingot.market_builders.exposure_eur6m",
         "adapter: ingot.market_builders.exposure_eur6m -> ingot.adapters.ore_eur_swap_curves"),
        ("core-boundary-direct", "ingot.ore_swap_pricing",
         "adapter: ingot.ore_swap_pricing -> ingot.adapters.ore_eur_swap_curves"),
        ("core-boundary-transitive", "ingot.calibration",
         "adapter: ingot.calibration.minimal_setup.fx_fit -> ingot.calibration.minimal_setup.gbp -> ingot.adapters.model_inputs.minimal_setup"),
        ("core-boundary-transitive", "ingot.collateral",
         "XML parser: ingot.collateral.lifecycle_adapter -> ingot.lifecycle -> ingot.lifecycle.events -> ingot.market -> ingot.market.contracts -> xml.etree.ElementTree"),
        ("core-boundary-transitive", "ingot.lifecycle",
         "XML parser: ingot.lifecycle.events -> ingot.market -> ingot.market.contracts -> xml.etree.ElementTree"),
        ("core-boundary-transitive", "ingot.market",
         "XML parser: ingot.market -> ingot.market.contracts -> xml.etree.ElementTree"),
        ("core-boundary-transitive", "ingot.market_builders",
         "XML reader/definition: ingot.market_builders.exposure_simulation_market -> ingot.market_builders.exposure_assembly -> ingot.ore_definitions.curves"),
        ("core-boundary-transitive", "ingot.simulation",
         "XML reader/definition: ingot.simulation.cross_asset_paths -> ingot.simulation.sobol_bridge -> ingot.ore_definitions.types"),
        ("module-over-20kb", "ingot.adapters.minimal_setup_compat_cli",
         "26033 bytes (limit 20480)"),
        ("module-over-20kb", "ingot.adapters.ore_eur_swap_curves",
         "21750 bytes (limit 20480)"),
    }
    assert {item.key for item in new} == expected_new
    assert {item.key for item in new}.isdisjoint(baseline_keys)
    assert len(findings) == len(data["findings"]) + len(expected_new)
