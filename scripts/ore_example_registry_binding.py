#!/usr/bin/env python3
"""Bind an original ORE example's selected EUR market to its raw quote sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import ore_example_inventory as inventory  # noqa: E402
sys.path.insert(0, str(REPO / "src"))
from ingot.risk_factors import QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry  # noqa: E402

CASE = "Examples/Legacy/Example_51/Input/ore.xml"


def _parameters(root: ET.Element, section: str) -> dict[str, str]:
    return {node.get("name", ""): (node.text or "").strip()
            for node in root.findall(f"./{section}/Parameter")}


def _source_path(entrypoint: str, configured: str) -> str:
    path = posixpath.normpath(posixpath.join(posixpath.dirname(entrypoint), configured))
    if not path.startswith("Examples/") or "/Output/" in path:
        raise ValueError(f"unsafe source path: {configured}")
    return path


def bind(source: inventory.GitSource, case: dict) -> dict:
    entrypoint = case["entrypoint"]
    raw = source.read(entrypoint)
    root = ET.fromstring(raw)
    setup, markets = _parameters(root, "Setup"), _parameters(root, "Markets")
    selected = markets["pricing"]
    market_path = _source_path(entrypoint, setup["marketConfigFile"])
    curve_path = _source_path(entrypoint, setup["curveConfigFile"])
    quotes_path = _source_path(entrypoint, setup["marketDataFile"])
    portfolio_path = _source_path(entrypoint, setup["portfolioFile"])
    market_raw, curve_raw, quote_raw = (source.read(path) for path in
                                        (market_path, curve_path, quotes_path))
    portfolio_raw = source.read(portfolio_path)
    trade_ids = [node.get("id") for node in ET.fromstring(portfolio_raw).findall("./Trade")]
    if not trade_ids or any(not value for value in trade_ids) or len(set(trade_ids)) != len(trade_ids):
        raise ValueError("source portfolio trade IDs are missing or duplicated")
    market, curves = ET.fromstring(market_raw), ET.fromstring(curve_raw)
    configuration = market.find(f"./Configuration[@id='{selected}']")
    if configuration is None:
        raise ValueError(f"pricing configuration {selected!r} is absent")
    discount_id = (configuration.findtext("DiscountingCurvesId") or "").strip()
    forwarding_id = (configuration.findtext("IndexForwardingCurvesId") or "").strip()
    discount_section = market.find(f"./DiscountingCurves[@id='{discount_id}']")
    forwarding_section = market.find(f"./IndexForwardingCurves[@id='{forwarding_id}']")
    if discount_section is None or forwarding_section is None:
        raise ValueError("selected discount or forwarding mapping is absent")
    raw_quotes: dict[str, list[float]] = {}
    for line in quote_raw.decode().splitlines():
        fields = line.partition("#")[0].split()
        if len(fields) == 3 and fields[0] == setup["asofDate"].replace("-", ""):
            raw_quotes.setdefault(fields[1], []).append(float(fields[2]))
    curve_nodes = {node.findtext("CurveId"): node for node in curves.findall("./YieldCurves/YieldCurve")}
    roles = []
    for section, role, attribute in ((discount_section, "DISCOUNT_CURVE", "currency"),
                                     (forwarding_section, "INDEX_CURVE", "name")):
        for node in section:
            qualifier = node.get(attribute, "")
            if role == "INDEX_CURVE" and not qualifier.startswith("EUR-"):
                continue
            if role == "DISCOUNT_CURVE" and qualifier != "EUR":
                continue
            reference = (node.text or "").strip()
            parts = reference.split("/")
            if len(parts) != 3 or parts[0] != "Yield" or parts[1] != "EUR":
                raise ValueError(f"unresolved selected curve reference {reference!r}")
            curve_id = parts[2]
            curve = curve_nodes.get(curve_id)
            if curve is None:
                raise ValueError(f"selected curve {curve_id!r} has no definition")
            sources = [n.text.strip() for n in curve.findall("./Segments/*/Quotes/Quote") if n.text and n.text.strip()]
            roles.append({"role": role, "qualifier": qualifier, "curve_reference": reference,
                          "curve_id": curve_id, "source_quote_ids": sources,
                          "missing_asof_quote_ids": sorted(set(sources) - raw_quotes.keys()),
                          "segment_types": sorted({(n.findtext("Type") or "").strip()
                                                   for n in curve.findall("./Segments/*")}),
                          "day_counter": (curve.findtext("YieldCurveDayCounter") or "").strip()})
    definitions = []
    for role in roles:
        for quote_id in role["source_quote_ids"]:
            if quote_id not in raw_quotes:
                continue
            if len(raw_quotes[quote_id]) != 1:
                raise ValueError(f"selected source quote {quote_id!r} has {len(raw_quotes[quote_id])} values")
            key = RiskFactorKey(role["role"], role["qualifier"], {"source": quote_id})
            definitions.append(RiskFactorDefinition(key, "market_rate", "decimal", "EUR",
                                                    "interest_rate", QuoteKey(quote_id)))
    registry = RiskFactorRegistry(definitions)
    return {
        "schema_version": 1, "status": "SOURCE_BOUND_DIAGNOSTIC",
        "ore_commit": source.commit, "entrypoint": entrypoint,
        "selected_trades": {**case["portfolio"], "trade_ids": trade_ids},
        "active_analytics": [item["type"] for item in case["active_analytics"]],
        "source_sha256": {path: hashlib.sha256(data).hexdigest() for path, data in
                          ((entrypoint, raw), (market_path, market_raw), (curve_path, curve_raw),
                           (quotes_path, quote_raw), (portfolio_path, portfolio_raw))},
        "pricing_market_selector": selected,
        "resolved_sections": {"DiscountingCurvesId": discount_id,
                              "IndexForwardingCurvesId": forwarding_id},
        "eur_curve_bindings": roles,
        "registry_digest": registry.digest,
        "registry_factor_count": len(registry.keys),
        "registry_definitions": [
            {"kind": key.kind, "qualifier": key.qualifier,
             "coordinate": dict(key.coordinate),
             "source_quote_id": registry.resolve(key).source_key.value,
             "source_market_rate": raw_quotes[registry.resolve(key).source_key.value][0]}
            for key in registry.keys],
        "sensitivity_execution": "UNSUPPORTED: source quotes bootstrap OIS/IBOR curves; current raw repricer requires direct-zero source quotes and an active supported sensitivity request",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.inventory.read_text())
    source = inventory.GitSource("/Users/gordonlee/Documents/Engine", inventory.ORE_COMMIT)
    if report["source"]["commit"] != source.commit:
        raise ValueError("inventory pin differs from ORE source")
    case = next(item for item in report["cases"] if item["entrypoint"] == CASE)
    result = bind(source, case)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "registry_factor_count": result["registry_factor_count"],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
