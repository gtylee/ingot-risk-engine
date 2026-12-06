"""Source-bound assembly of selected ORE market data into typed snapshots."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_market_selection import (
    MarketSelectionError, ResolvedMarketRole, resolve_market_roles,
)
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.domain import RunRequest, ValuationContext
from ingot.errors import UnsupportedInputError
from ingot.market.build import build_market_from_snapshot
from ingot.market_graph import DependencyNode, MarketDependencyGraph
from ingot.market_types import BuiltMarket, MarketSnapshot, SelectedCurveSpec
from ingot.market.ql_conventions import _day_counter


@dataclass(frozen=True, slots=True)
class _SourceMarketAssembly:
    snapshot: MarketSnapshot
    market: BuiltMarket
    pricing_role: ResolvedMarketRole
    graph_digest: str
    source_hashes: tuple[tuple[str, str], ...]
    quote_residuals: tuple[tuple[str, float], ...]


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError("MinimalSetup source input must be a regular file")
    return path.read_bytes()


def _parameters(parent: ET.Element | None, label: str) -> dict[str, str]:
    if parent is None:
        raise UnsupportedInputError(f"MinimalSetup {label} section is missing")
    result: dict[str, str] = {}
    for node in parent.findall("./Parameter"):
        name = (node.get("name") or "").strip()
        value = (node.text or "").strip()
        if not name or not value or name in result:
            raise UnsupportedInputError(f"MinimalSetup {label} has an empty or duplicate parameter")
        result[name] = value
    return result


def _one(root: ET.Element, path: str, label: str) -> ET.Element:
    found = root.findall(path)
    if len(found) != 1:
        raise UnsupportedInputError(f"MinimalSetup needs exactly one {label}")
    return found[0]


def _selected_selector(root: ET.Element) -> str:
    markets = _parameters(root.find("Markets"), "Markets")
    selector = markets.get("pricing", "")
    if not selector:
        raise UnsupportedInputError("MinimalSetup pricing selector is missing")
    return selector


def _source_files(source: Path | MinimalSetupRequest, required_pin: Mapping[str, str] | None
                  ) -> tuple[dict[str, bytes], dict[str, Path]]:
    names = ("ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
             "market_20160205_flat.txt")
    if isinstance(source, MinimalSetupRequest):
        source.validate_source_files()
        paths = {name: (source.ore_file if name == "ore.xml" else source.files[name])
                 for name in names}
    else:
        root = Path(source)
        paths = {name: root / name for name in names}
    files = {name: _read(path) for name, path in paths.items()}
    if required_pin:
        for name, expected in required_pin.items():
            if sha256(files[name]).hexdigest() != expected:
                raise UnsupportedInputError(f"MinimalSetup {name} differs from the bounded GBP source")
    return files, paths


def _asof(root: ET.Element) -> date:
    setup = _parameters(root.find("Setup"), "Setup")
    raw = setup.get("asofDate", "")
    try:
        value = datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError as exc:
        raise UnsupportedInputError("MinimalSetup requires a supported as-of date") from exc
    if value != date(2016, 2, 5):
        raise UnsupportedInputError("MinimalSetup adapter supports the pinned 2016-02-05 market date")
    return value


def _base_currency(root: ET.Element) -> str:
    nodes = root.findall("./Analytics/Analytic[@type='npv']")
    selected = []
    for node in nodes:
        parameters = _parameters(node, "NPV analytic")
        if parameters.get("active", "N").upper() == "Y":
            selected.append(parameters.get("baseCurrency", "").upper())
    if len(selected) != 1 or len(selected[0]) != 3 or not selected[0].isalpha():
        raise UnsupportedInputError("MinimalSetup requires one active NPV base currency")
    return selected[0]


def _yield_reference(reference: str, currency: str, role: str) -> str:
    parts = reference.split("/") if isinstance(reference, str) else ()
    if (len(parts) != 3 or parts[0] != "Yield" or parts[1].upper() != currency
            or not parts[2] or any(part != part.strip() for part in parts)):
        raise UnsupportedInputError(f"selected {role} reference is not a direct {currency} yield curve")
    return parts[2]


def _quote_values(market_bytes: bytes, asof: date, required: set[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    for line_number, line in enumerate(market_bytes.decode("utf-8").splitlines(), start=1):
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if len(fields) != 3:
            raise UnsupportedInputError(f"invalid MinimalSetup quote record on line {line_number}")
        quote_date, quote_id, value_text = fields
        if quote_id not in required:
            continue
        if quote_date != asof.strftime("%Y%m%d"):
            raise UnsupportedInputError(f"selected MinimalSetup quote {quote_id} has a different date")
        if quote_id in values:
            raise UnsupportedInputError(f"duplicate MinimalSetup quote {quote_id}")
        try:
            value = float(value_text)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid MinimalSetup quote {quote_id}") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"nonfinite MinimalSetup quote {quote_id}")
        values[quote_id] = value
    if set(values) != required:
        missing = sorted(required - values.keys())
        raise UnsupportedInputError(f"missing MinimalSetup source quote(s): {missing}")
    return values


def _quote_currency(quote_id: str, spec: SelectedCurveSpec) -> None:
    parts = quote_id.split("/")
    if (len(parts) != 6 or parts[0].upper() != "ZERO" or parts[1].upper() != "RATE"
            or parts[2].upper() != spec.currency.upper() or parts[3] != spec.curve_id):
        raise UnsupportedInputError(f"source quote {quote_id!r} does not bind to the selected curve")


def _curve_residuals(market: BuiltMarket, snapshot: MarketSnapshot,
                     quotes: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    curves: dict[str, ql.YieldTermStructure] = {}
    for currency, curve_id in snapshot.currency_discount_curves.items():
        curves[curve_id] = market.discount_curves[currency]
    for index, curve_id in snapshot.index_forward_curves.items():
        curves[curve_id] = market.forwarding_curves[index]
    compounding = {"simple": ql.Simple, "continuous": ql.Continuous,
                   "compounded": ql.Compounded}
    frequency = {"annual": ql.Annual, "semiannual": ql.Semiannual,
                 "quarterly": ql.Quarterly, "monthly": ql.Monthly,
                 "weekly": ql.Weekly, "daily": ql.Daily}
    results = []
    for curve_id, spec in snapshot.curve_specs.items():
        convention = spec.zero_convention
        if convention is None or len(spec.quote_specs) != 1:
            raise UnsupportedInputError("MinimalSetup source closure requires one direct zero quote per curve")
        quote = spec.quote_specs[0]
        rate = quotes[quote.quote_id]
        curve = curves[curve_id]
        pillar = curve.nodes()[-1][0]
        day_counter = _day_counter(convention.day_counter)
        compounded = compounding.get(convention.compounding.lower())
        compounding_frequency = frequency.get(convention.compounding_frequency.lower())
        if compounded is None or compounding_frequency is None:
            raise UnsupportedInputError("MinimalSetup direct-zero compounding is unsupported")
        implied = float(curve.zeroRate(pillar, day_counter, compounded,
                                       compounding_frequency).rate())
        residual = implied - rate
        if not isfinite(residual) or abs(residual) > 1e-10:
            raise UnsupportedInputError(f"source direct-zero quote {quote.quote_id} fails independent reprice")
        results.append((quote.quote_id, residual))
    return tuple(results)


def _graph_digest(snapshot: MarketSnapshot) -> str:
    roles_by_curve: dict[str, set[str]] = {curve_id: set() for curve_id in snapshot.curve_specs}
    for currency, curve_id in snapshot.currency_discount_curves.items():
        roles_by_curve[curve_id].add(f"discount:{currency}")
    for index, curve_id in snapshot.index_forward_curves.items():
        roles_by_curve[curve_id].add(f"forward:{index}")
    config = snapshot.selected_market_role
    if config is None:
        raise UnsupportedInputError("selected ORE pricing role is required for market lineage")
    builder_version = f"QuantLib-{ql.__version__}"
    nodes = []
    for curve_id, spec in snapshot.curve_specs.items():
        roles = roles_by_curve[curve_id]
        section = ("DiscountingCurves" if any(role.startswith("discount:") for role in roles)
                   else "IndexForwardingCurves")
        section_id = config.objects[section].selected_id
        recipe = "ore-direct-zero-" + (spec.zero_convention.compounding.lower()
                                       if spec.zero_convention else "unsupported")
        nodes.append(DependencyNode(
            curve_id, f"{config.selected_configuration}/{section_id}", builder_version,
            recipe, tuple(roles)))
    return MarketDependencyGraph(tuple(nodes), ()).build_plan(snapshot.asof).digest


def _assemble_source_market(
    source_input: Path | MinimalSetupRequest,
    *,
    required_currencies: tuple[str, ...],
    required_indices: tuple[str, ...],
    required_fx_pairs: tuple[tuple[str, str], ...] = (),
    expected_selector: str | None,
    expected_resolved_configuration: str,
    pinned_source: Mapping[str, str] | None = None,
    market_role_name: str = "pricing",
) -> _SourceMarketAssembly:
    resolved_request = (source_input if isinstance(source_input, MinimalSetupRequest)
                        else None)
    source = (resolved_request.input_root if resolved_request is not None
              else Path(source_input))
    files, paths = _source_files(source_input, pinned_source)
    root = ET.fromstring(files["ore.xml"])
    asof = _asof(root)
    selector = (resolved_request.selected_markets[market_role_name]
                if resolved_request is not None else _selected_selector(root))
    if expected_selector is not None and selector != expected_selector:
        raise UnsupportedInputError("MinimalSetup ORE pricing selector differs from the bounded source")
    base_currency = _base_currency(root)
    try:
        role = (resolved_request.resolved_market_roles[market_role_name]
                if resolved_request is not None
                else resolve_market_roles(root, paths["todaysmarket.xml"])["pricing"])
    except (KeyError, MarketSelectionError) as exc:
        raise UnsupportedInputError(
            f"MinimalSetup selected {market_role_name} role is invalid: {exc}") from exc
    if role.selected_configuration != expected_resolved_configuration:
        raise UnsupportedInputError("MinimalSetup pricing selector resolved to an unsupported configuration")

    discounts: dict[str, str] = {}
    for currency in required_currencies:
        reference = role.objects["DiscountingCurves"].values.get(currency)
        if reference is None:
            raise UnsupportedInputError(f"selected pricing role lacks discounting for {currency}")
        discounts[currency] = _yield_reference(reference, currency, "discounting")
    forwards: dict[str, str] = {}
    for index in required_indices:
        reference = role.objects["IndexForwardingCurves"].values.get(index)
        if reference is None:
            raise UnsupportedInputError(f"selected pricing role lacks forwarding for {index}")
        currency = index[:3].upper()
        try:
            from ingot.conventions.indices import resolve_index
            if resolve_index(index).currency != currency:
                raise UnsupportedInputError(f"selected index {index} has inconsistent currency")
        except ValueError as exc:
            raise UnsupportedInputError(f"selected index {index} is unsupported") from exc
        forwards[index] = _yield_reference(reference, currency, "index forwarding")

    spot_references: dict[tuple[str, str], str] = {}
    for pair in required_fx_pairs:
        reference = role.objects["FxSpots"].values.get("".join(pair))
        if reference is None:
            raise UnsupportedInputError(f"selected pricing role lacks FX spot {pair[0]}/{pair[1]}")
        parts = reference.split("/")
        if parts != ["FX", pair[0], pair[1]]:
            raise UnsupportedInputError(f"selected FX spot reference does not match {pair[0]}/{pair[1]}")
        spot_references[pair] = reference

    # Structural topology checks bind economic roles while allowing curve and
    # section identifiers to come from the selected ORE configuration.
    for index in required_indices:
        if index.endswith("-SONIA") or index.endswith("-EONIA"):
            currency = index[:3]
            if discounts.get(currency) != forwards[index]:
                raise UnsupportedInputError(f"overnight index {index} must use its selected discount curve")
    for currency in {name[:3] for name in required_indices
                     if "LIBOR" in name or "EURIBOR" in name}:
        projection_ids = {curve_id for name, curve_id in forwards.items()
                          if name.startswith(currency) and ("LIBOR" in name or "EURIBOR" in name)}
        if len(projection_ids) != 1 or next(iter(projection_ids)) == discounts.get(currency):
            raise UnsupportedInputError(f"selected {currency} IBOR index roles require one separate projection curve")

    curve_ids = set(discounts.values()) | set(forwards.values())
    curve_request = SimpleNamespace(curve_config_file=paths["curveconfig.xml"],
                                    conventions_file=paths["conventions.xml"])
    specs = resolve_curve_specs(curve_request, curve_ids)
    if set(specs) != curve_ids:
        raise UnsupportedInputError("selected MinimalSetup curve definitions are incomplete")
    for curve_id, spec in specs.items():
        if spec.zero_convention is None or len(spec.quote_specs) != 1:
            raise UnsupportedInputError(f"selected MinimalSetup curve {curve_id} is not a single direct zero")
        quote = spec.quote_specs[0]
        if quote.segment_type.lower() != "zero":
            raise UnsupportedInputError(f"selected MinimalSetup curve {curve_id} has an unsupported quote segment")
        _quote_currency(quote.quote_id, spec)

    quote_ids = {item.quote_id for spec in specs.values() for item in spec.quote_specs}
    raw_quotes = _quote_values(files["market_20160205_flat.txt"], asof, quote_ids)
    quote_values = dict(raw_quotes)
    fx_spots: dict[tuple[str, str], float] = {}
    fx_conventions = {}
    for pair, reference in spot_references.items():
        parts = reference.split("/")
        quote_id = f"FX/RATE/{parts[1]}/{parts[2]}"
        fx_values = _quote_values(files["market_20160205_flat.txt"], asof, {quote_id})
        if fx_values[quote_id] <= 0:
            raise UnsupportedInputError(f"selected FX quote {quote_id} must be positive")
        quote_values.update(fx_values)
        fx_spots[pair] = fx_values[quote_id]
        fx_conventions[pair] = resolve_fx_spot_convention(paths["conventions.xml"], pair)

    curve_quotes = {
        curve_id: tuple((item.quote_id, raw_quotes[item.quote_id]) for item in spec.quote_specs)
        for curve_id, spec in specs.items()
    }
    source_hashes = tuple((name, sha256(data).hexdigest()) for name, data in files.items())
    source_sha256 = {
        "curve_config_file": sha256(files["curveconfig.xml"]).hexdigest(),
        "conventions_file": sha256(files["conventions.xml"]).hexdigest(),
        "market_config_file": sha256(files["todaysmarket.xml"]).hexdigest(),
        "market_data_file": sha256(files["market_20160205_flat.txt"]).hexdigest(),
    }
    snapshot = MarketSnapshot(
        asof, base_currency, quote_values, curve_quotes, discounts, forwards, fx_spots,
        role, specs, spot_references, source_sha256, {}, fx_conventions)
    request = RunRequest(
        ValuationContext(asof, base_currency), (), source, source / "Output",
        paths["market_20160205_flat.txt"], None, paths["curveconfig.xml"],
        paths["conventions.xml"], paths["todaysmarket.xml"], selector, {})
    market = build_market_from_snapshot(request, snapshot)
    graph_digest = _graph_digest(snapshot)
    residuals = _curve_residuals(market, snapshot, raw_quotes)
    return _SourceMarketAssembly(snapshot, market, role, graph_digest,
                                  source_hashes, residuals)


__all__ = ["_SourceMarketAssembly", "_assemble_source_market"]
