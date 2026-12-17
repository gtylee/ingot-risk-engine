"""Source-bound nominal and inflation market closure for CPI/YY swap pricing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _build_curve_closure
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import _read_quotes
from ingot.adapters.market_inputs.ore_inflation_curve import (
    calibrate_ore_inflation_curve, resolve_inflation_definition,
)
from ingot.adapters.ore_index_inputs import index_override
from ingot.adapters.ore_swap_portfolio import _date, _text, parse_global_fixings
from ingot.adapters.ore_trade_input import _use_at_par_coupons_curves, _use_at_par_coupons_trades
from ingot.adapters.product_inputs.ore_inflation_swap import read_ore_inflation_swaps
from ingot.adapters.source_binding import bind_source_file
from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _currency
from ingot.errors import UnsupportedInputError
from ingot.market.inflation import InflationSwapMarket
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.inflation_curve import InflationCurveCalibration
from ingot.products.inflation_swap import InflationSwapPrice, price_inflation_swap
from ingot.products.inflation_terms import InflationSwapContract


@dataclass(frozen=True, slots=True)
class SourceInflationSwap:
    contract: InflationSwapContract
    market: InflationSwapMarket
    local_to_base_fx: float
    base_currency: str

    def __post_init__(self):
        if (self.contract.currency != self.market.currency
                or len(self.base_currency) != 3 or not self.base_currency.isalpha()
                or not isfinite(self.local_to_base_fx) or self.local_to_base_fx <= 0
                or (self.contract.currency == self.base_currency and self.local_to_base_fx != 1.0)):
            raise ValueError("source inflation trade has invalid local/base market identity")

    def price(self) -> InflationSwapPrice:
        return price_inflation_swap(self.contract, self.market)


@dataclass(frozen=True, slots=True)
class SourceInflationPortfolio:
    """Original inputs and calibrated curve evidence; only CPI/YY trades selected."""

    asof: date
    base_currency: str
    trades: tuple[SourceInflationSwap, ...]
    curves: Mapping[str, InflationCurveCalibration]
    nominal_curve_residuals: Mapping[str, float]
    source_hashes: Mapping[str, str]
    market_role: str
    nominal_curves: Mapping[str, DatedCurve]
    discount_references: Mapping[str, str]
    projection_references: Mapping[str, str]
    fx_spots_asof: Mapping[tuple[str, str], float]

    def __post_init__(self):
        for field in ("curves", "nominal_curve_residuals", "source_hashes", "nominal_curves",
                      "discount_references", "projection_references", "fx_spots_asof"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))


def _parameters(node: ET.Element) -> dict[str, str]:
    if node is None:
        raise UnsupportedInputError("required ORE parameter section is missing")
    rows = node.findall("Parameter")
    result = {row.get("name", ""): (row.text or "").strip() for row in rows}
    if len(result) != len(rows) or "" in result:
        raise UnsupportedInputError("duplicate or empty ORE parameter name")
    return result


def _unique_section(root, tag, identifier):
    found = [node for node in root.findall(tag) if node.get("id", "default") == identifier]
    if len(found) > 1:
        raise UnsupportedInputError(f"duplicate {tag} selector {identifier!r}")
    return found[0] if found else None


def _mapping(root: ET.Element, selector: str, section: str, child_tag: str, key_attr: str):
    """Resolve one named ORE market-object section, with per-key default fallback."""
    default = _unique_section(root, "Configuration", "default")
    choice = _unique_section(root, "Configuration", selector)
    tag = section + "Id"
    def select(node, fallback):
        if node is None:
            return fallback
        values = node.findall(tag)
        if len(values) > 1 or (values and not (values[0].text or "").strip()):
            raise UnsupportedInputError(f"invalid {tag}")
        return values[0].text.strip() if values else fallback
    default_id = select(default, "default")
    chosen_id = select(choice, default_id)
    merged = {}
    for section_id in dict.fromkeys((default_id, chosen_id)):
        node = _unique_section(root, section, section_id)
        if node is None:
            continue
        seen = set()
        for child in node:
            key = (child.get(key_attr) or "").strip()
            value = (child.text or "").strip()
            if (child.tag != child_tag or set(child.attrib) != {key_attr}
                    or not key or not value or key in seen or len(child)):
                raise UnsupportedInputError(f"invalid {section} market object")
            seen.add(key)
            merged[key] = value
    return merged


def _nominal_references(config: ET.Element, seed: set[str]) -> tuple[str, ...]:
    """Resolve source-declared nominal dependencies by curve identity, not currency defaults."""
    definitions = {}
    for node in config.findall("./YieldCurves/YieldCurve"):
        curve_id = _text(node, "CurveId")
        if curve_id in definitions:
            raise UnsupportedInputError("duplicate yield curve identity")
        definitions[curve_id] = node
    pending = set(seed)
    resolved = set()
    dependency_tags = {"DiscountCurve", "ProjectionCurve", "ProjectionCurvePay",
                       "ProjectionCurveReceive", "ProjectionCurveDomestic", "ProjectionCurveForeign"}
    while pending:
        reference = pending.pop()
        fields = reference.split("/")
        if len(fields) != 3 or fields[0] != "Yield" or fields[2] not in definitions:
            raise UnsupportedInputError(f"unknown nominal reference {reference!r}")
        node = definitions[fields[2]]
        if _text(node, "Currency") != fields[1]:
            raise UnsupportedInputError("yield currency differs from source reference")
        resolved.add(reference)
        for child in node.iter():
            if child.tag not in dependency_tags:
                continue
            dep = (child.text or "").strip()
            if not dep:
                continue
            if "/" in dep:
                dep_ref = dep
            else:
                if dep not in definitions:
                    raise UnsupportedInputError(f"unknown nominal dependency {dep!r}")
                dep_ref = f"Yield/{_text(definitions[dep], 'Currency')}/{dep}"
            if dep_ref not in resolved:
                pending.add(dep_ref)
    return tuple(sorted(resolved))


def _typed_curve(reference: str, curve: ql.YieldTermStructure, provenance: str):
    if not isinstance(curve, ql.DiscountCurve):
        raise UnsupportedInputError(f"nominal curve {reference!r} is not frozen log-linear discount")
    return DatedCurve(reference, reference.split("/")[1],
                      tuple((d.to_date(), float(v)) for d, v in zip(curve.dates(), curve.discounts())),
                      curve.dayCounter().name(), extrapolate=curve.allowsExtrapolation(),
                      provenance=provenance)


def _fx_conversion(currency: str, base_currency: str, spots: Mapping[str, CcsFxSpot]) -> float:
    if currency == base_currency:
        return 1.0
    direct = [s.value for s in spots.values() if s.pair == currency + base_currency]
    inverse = [1.0 / s.value for s in spots.values() if s.pair == base_currency + currency]
    unique = direct + inverse
    if len(unique) != 1 or not isfinite(unique[0]) or unique[0] <= 0:
        raise UnsupportedInputError(f"explicit local-to-base spot is unavailable for {currency}/{base_currency}")
    return unique[0]


def build_source_inflation_portfolio(
    ore_xml: Path, *, market_role: str = "pricing", include_all_selected_curves: bool = True,
    additional_projection_indices: tuple[str, ...] = (), require_trades: bool = True,
    trade_ids: tuple[str, ...] | None = None,
) -> SourceInflationPortfolio:
    """Build CPI/YY swaps from unchanged ORE run inputs and selected market roles.

    This deliberately owns only inflation products. Other portfolio trades,
    risk types and report publishing remain with their corresponding adapter.
    """
    run = bind_source_file(Path(ore_xml), "ORE run")
    root = ET.fromstring(run.contents)
    if root.tag != "ORE" or market_role not in {"pricing", "sensitivity"}:
        raise UnsupportedInputError("ORE pricing/sensitivity market role is required")
    setup_node = root.find("Setup")
    setup = _parameters(setup_node)
    if not _use_at_par_coupons_curves(setup_node):
        raise UnsupportedInputError("source nominal closure requires at-par curve coupons")
    trade_policy = _use_at_par_coupons_trades(setup_node)
    if setup.get("implyTodaysFixings", "N") != "N":
        raise UnsupportedInputError("source inflation requires explicit non-implied historical fixing policy")
    asof = _date(setup["asofDate"])
    case_root = run.path.parent.parent if run.path.parent.name.lower() == "input" else run.path.parent
    input_dir = (case_root / setup.get("inputPath", "Input")).resolve()
    keys = ("curveConfigFile", "conventionsFile", "marketDataFile", "fixingDataFile",
            "marketConfigFile", "pricingEnginesFile", "portfolioFile")
    sources = {key: bind_source_file(input_dir / setup[key], key) for key in keys}
    roots = {key: ET.fromstring(sources[key].contents) for key in
             ("curveConfigFile", "conventionsFile", "marketConfigFile", "pricingEnginesFile")}
    engines = [n for n in roots["pricingEnginesFile"].findall("Product") if n.get("type") == "Swap"]
    if (len(engines) != 1 or engines[0].findtext("Model") != "DiscountedCashflows"
            or engines[0].findtext("Engine") != "DiscountingSwapEngine"
            or engines[0].findall("./ModelParameters/*")):
        raise UnsupportedInputError("selected swap engine is not supported discounted cashflows")
    npv = root.find("./Analytics/Analytic[@type='npv']")
    base_currency = _parameters(npv).get("baseCurrency")
    if not base_currency:
        raise UnsupportedInputError("source NPV base currency is required")
    base_currency = _currency(base_currency, "source NPV base currency")
    selector = _parameters(root.find("Markets")).get(market_role)
    if not selector:
        raise UnsupportedInputError(f"missing ORE {market_role} market selector")
    market_xml = roots["marketConfigFile"]
    discounts = _mapping(market_xml, selector, "DiscountingCurves", "DiscountingCurve", "currency")
    projections = _mapping(market_xml, selector, "IndexForwardingCurves", "Index", "name")
    inflation = {kind: _mapping(market_xml, selector, section, child, "name")
                 for kind, section, child in (
                     ("ZC", "ZeroInflationIndexCurves", "ZeroInflationIndexCurve"),
                     ("YY", "YYInflationIndexCurves", "YYInflationIndexCurve"))}
    spot_mapping = _mapping(market_xml, selector, "FxSpots", "FxSpot", "pair")
    spot_ids = {}
    for pair, reference in spot_mapping.items():
        fields = reference.split("/")
        if len(fields) != 3 or fields[0] != "FX" or "".join(fields[1:]) != pair:
            raise UnsupportedInputError("FX spot reference orientation mismatch")
        spot_ids[reference] = "FX/RATE/" + "/".join(fields[1:])
    contracts = read_ore_inflation_swaps(
        sources["portfolioFile"].contents, require_trades=require_trades, trade_ids=trade_ids)
    refs = set()
    selected_inflation = {}
    selected_discounts, selected_projections = {}, {}
    for contract in contracts:
        leg = contract.inflation_leg
        kind = "ZC" if leg.kind == "CPI" else "YY"
        try:
            discount_ref = discounts[contract.currency]
            projection_ref = projections[contract.floating_leg.terms.index_name]
            infl_ref = inflation[kind][leg.index_name]
        except KeyError as exc:
            raise UnsupportedInputError(f"missing selected inflation swap market role: {exc}") from exc
        if (infl_ref.split("/")[1:2] != [leg.index_name]
                or infl_ref in selected_inflation and selected_inflation[infl_ref] != kind):
            raise UnsupportedInputError("selected inflation reference/index/kind mismatch")
        refs.update((discount_ref, projection_ref))
        selected_discounts[contract.currency] = discount_ref
        selected_projections[contract.floating_leg.terms.index_name] = projection_ref
        selected_inflation[infl_ref] = kind
    if len(set(additional_projection_indices)) != len(additional_projection_indices):
        raise UnsupportedInputError("duplicate cross-gamma projection dependency")
    for index in additional_projection_indices:
        currency = resolve_index(index).currency
        if index not in projections or currency not in selected_discounts:
            raise UnsupportedInputError("additional index must be explicitly configured for selected currency")
        reference = projections[index]
        if reference.split("/")[:2] != ["Yield", currency]:
            raise UnsupportedInputError("cross-gamma projection reference currency mismatch")
        selected_projections[index] = reference
        refs.add(reference)
    if include_all_selected_curves:
        for kind, mapping in inflation.items():
            for index, ref in mapping.items():
                if ref.split("/")[1:2] != [index] or ref in selected_inflation and selected_inflation[ref] != kind:
                    raise UnsupportedInputError("inflation market reference/index/kind mismatch")
                selected_inflation[ref] = kind

    config = roots["curveConfigFile"]
    for reference in selected_inflation:
        refs.add(_text(resolve_inflation_definition(config, reference), "NominalTermStructure"))
    source_paths = {key: value.path for key, value in sources.items()}
    references = _nominal_references(config, refs)
    # Select only the FX quotes actually used by the local/base conversion
    # and the configured nominal dependency graph.
    needed_spots = set()
    if any(index_override(roots["conventionsFile"], index) is not None for index in selected_projections):
        raise UnsupportedInputError("custom nominal index overrides are outside inflation swap pricing")
    for contract in contracts:
        if contract.currency != base_currency:
            needed_spots.update(ref for ref in spot_ids if
                                set(ref.split("/")[1:]) == {contract.currency, base_currency})
    definitions = {node.findtext("CurveId"): node for node in config.findall("./YieldCurves/YieldCurve")}
    for ref in references:
        for node in definitions[ref.split("/")[-1]].findall(".//SpotRate"):
            quote = (node.text or "").strip()
            matches = [key for key, q in spot_ids.items() if q == quote]
            if len(matches) != 1:
                raise UnsupportedInputError(f"selected nominal dependency spot {quote!r} is unavailable")
            needed_spots.add(matches[0])
    raw_spots = _read_quotes(sources["marketDataFile"].path, asof,
                             {spot_ids[ref] for ref in needed_spots}, set())
    spots = {ref: CcsFxSpot(ref, "".join(ref.split("/")[1:]), spot_ids[ref], raw_spots[spot_ids[ref]])
             for ref in needed_spots}
    nominal_ql, blockers, _, residuals = _build_curve_closure(
        references, source_paths, asof, {}, spots)
    if blockers or set(nominal_ql) != set(references):
        raise UnsupportedInputError(f"selected inflation nominal closure incomplete: {blockers}")
    hashes = {"ore_xml": run.sha256, **{key: value.sha256 for key, value in sources.items()}}
    provenance = sha256(repr(sorted(hashes.items())).encode()).hexdigest()
    nominal = {ref: _typed_curve(ref, curve, provenance) for ref, curve in nominal_ql.items()}
    history = parse_global_fixings(sources["fixingDataFile"].contents.decode("utf-8"))
    calibrated = {
        reference: calibrate_ore_inflation_curve(
            reference=reference, kind=kind, configuration=config,
            conventions=roots["conventionsFile"], asof=asof,
            market_file=source_paths["marketDataFile"], fixings=history,
            nominal_curves=nominal, provenance=provenance)
        for reference, kind in selected_inflation.items()
    }
    values = []
    for contract in contracts:
        leg = contract.inflation_leg
        kind = "ZC" if leg.kind == "CPI" else "YY"
        index = contract.floating_leg.terms.index_name
        selected_curve = calibrated[inflation[kind][leg.index_name]].curve
        market = InflationSwapMarket(
            selector, nominal[discounts[contract.currency]], nominal[projections[index]],
            index, selected_curve,
            {(name, day): v for (name, day), v in history.items() if name == index and day <= asof},
            provenance, True, trade_policy)
        values.append(SourceInflationSwap(
            contract, market, _fx_conversion(contract.currency, base_currency, spots), base_currency))
    # The shared nominal builder reopens only raw inputs; detect changes while
    # it builds rather than labelling results with a stale digest.
    if any(bind_source_file(value.path, key).sha256 != value.sha256 for key, value in sources.items()):
        raise UnsupportedInputError("inflation source inputs changed during market construction")
    raw_spot_pairs = {(spot.pair[:3], spot.pair[3:]): spot.value for spot in spots.values()}
    return SourceInflationPortfolio(
        asof, base_currency, tuple(values), calibrated, residuals, hashes, market_role,
        nominal, selected_discounts, selected_projections, raw_spot_pairs)
