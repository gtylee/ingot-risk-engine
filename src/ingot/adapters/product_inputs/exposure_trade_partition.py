"""Source-order product partitions for one calibrated Exposure portfolio."""
from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from xml.etree import ElementTree as ET

from ingot.conventions.indices import resolve_index
from ingot.errors import UnsupportedInputError


class ExposureTradeKind(str, Enum):
    FIXED_SWAP = "fixed_swap"
    TERM_SWAP = "term_swap"
    OVERNIGHT_SWAP = "overnight_swap"
    CCS = "cross_currency_swap"
    FX_FORWARD = "fx_forward"
    FX_OPTION = "fx_option"
    CAPFLOOR = "capfloor"
    FRA = "fra"
    EXERCISE = "exercise"
    EQUITY_FORWARD = "equity_forward"
    EQUITY_OPTION = "equity_option"


def supports_equity_xva_partition(kinds: Set[ExposureTradeKind]) -> bool:
    """The fixed-equity route owns only equity, fixed/fixed and FX forwards."""
    equity = {ExposureTradeKind.EQUITY_FORWARD, ExposureTradeKind.EQUITY_OPTION}
    return bool(kinds & equity) and kinds <= equity | {
        ExposureTradeKind.FIXED_SWAP, ExposureTradeKind.FX_FORWARD}


@dataclass(frozen=True, slots=True)
class ExposureTradePartition:
    """One source portfolio's exact, disjoint trade routing receipt."""

    ordered: tuple[tuple[str, ExposureTradeKind], ...]
    source_sha256: str

    def __post_init__(self):
        ids = self.trade_ids
        if (not ids or any(not isinstance(key, str) or not key for key in ids)
                or len(ids) != len(set(ids))
                or any(not isinstance(kind, ExposureTradeKind) for _, kind in self.ordered)
                or not isinstance(self.source_sha256, str) or len(self.source_sha256)!=64
                or any(ch not in "0123456789abcdef" for ch in self.source_sha256)):
            raise UnsupportedInputError("invalid source exposure trade partition")

    @property
    def trade_ids(self):
        return tuple(key for key, _ in self.ordered)

    @property
    def kinds(self):
        return frozenset(kind for _, kind in self.ordered)

    def select(self, kind: ExposureTradeKind) -> tuple[str, ...]:
        return tuple(key for key, value in self.ordered if value is kind)


def source_portfolio_root(assembly) -> ET.Element:
    """Read only the already-bound, whole original source portfolio."""
    assembly.assert_sources_unchanged()
    raw = assembly.source_files["portfolioFile"].read_bytes()
    if sha256(raw).hexdigest() != assembly.source_sha256["portfolioFile"]:
        raise UnsupportedInputError("source exposure portfolio hash differs")
    root = ET.fromstring(raw)
    if root.tag != "Portfolio":
        raise UnsupportedInputError("source Exposure portfolio requires Portfolio")
    return root


def source_trade_nodes(assembly, trade_ids: tuple[str, ...], product: str):
    if not trade_ids or len(trade_ids) != len(set(trade_ids)):
        raise UnsupportedInputError("source exposure subset requires unique trade IDs")
    root = source_portfolio_root(assembly)
    wanted = set(trade_ids)
    nodes = {}
    for node in root:
        key = node.get("id")
        if key not in wanted:
            continue
        if (node.tag != "Trade" or key in nodes
                or node.findtext("TradeType") != product):
            raise UnsupportedInputError(f"source {product} partition differs from trade IDs")
        nodes[key] = node
    if set(nodes) != wanted:
        raise UnsupportedInputError(f"source {product} partition is missing assigned trades")
    return tuple(nodes[key] for key in trade_ids)


def _classify_swap(node) -> ExposureTradeKind:
    legs = node.findall("./SwapData/LegData")
    currencies = {(leg.findtext("Currency") or "").strip() for leg in legs}
    if len(currencies) > 1:
        return ExposureTradeKind.CCS
    indices = tuple((leg.findtext("./FloatingLegData/Index") or "").strip()
                    for leg in legs if leg.findtext("LegType") == "Floating")
    if legs and "" not in currencies and all(leg.findtext("LegType") == "Fixed" for leg in legs):
        return ExposureTradeKind.FIXED_SWAP
    if not legs or "" in currencies or not indices or not all(indices):
        raise UnsupportedInputError("source same-currency swap index/legs are incomplete")
    try:
        conventions = tuple(resolve_index(name) for name in indices)
    except ValueError as exc:
        raise UnsupportedInputError("source swap index family cannot be resolved") from exc
    if all(item.overnight for item in conventions):
        return ExposureTradeKind.OVERNIGHT_SWAP
    if not any(item.overnight for item in conventions):
        return ExposureTradeKind.TERM_SWAP
    raise UnsupportedInputError("mixed term and overnight floating swap legs are unsupported")


def classify_exposure_trade_kind(node) -> ExposureTradeKind:
    """Resolve actual raw product/leg capability before a market is built."""
    product=node.findtext("TradeType")
    products = {
        "FxForward": ExposureTradeKind.FX_FORWARD,
        "EquityForward": ExposureTradeKind.EQUITY_FORWARD,
        "EquityOption": ExposureTradeKind.EQUITY_OPTION,
        "FxOption": ExposureTradeKind.FX_OPTION,
        "CapFloor": ExposureTradeKind.CAPFLOOR,
        "ForwardRateAgreement": ExposureTradeKind.FRA,
        "Swaption": ExposureTradeKind.EXERCISE,
        "CallableSwap": ExposureTradeKind.EXERCISE,
    }
    try:
        return _classify_swap(node) if product=="Swap" else products[product]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported source exposure product {product!r}") from exc


def partition_exposure_portfolio(assembly) -> ExposureTradePartition:
    """Classify by actual product/leg terms, never filename or fixture IDs."""
    root = source_portfolio_root(assembly)
    ordered = []
    for node in root:
        key, product = node.get("id"), node.findtext("TradeType")
        if node.tag != "Trade" or not key or key != key.strip():
            raise UnsupportedInputError("source exposure trade requires exact named identity")
        ordered.append((key, classify_exposure_trade_kind(node)))
    result = ExposureTradePartition(tuple(ordered), assembly.source_sha256["portfolioFile"])
    assembly.assert_sources_unchanged()
    return result


def require_exposure_engine(assembly, product: str, model: str, engine: str):
    """Restrict selected native market engine to represented economics."""
    assembly.assert_sources_unchanged()
    root = ET.fromstring(assembly.source_files["pricingEnginesFile"].read_bytes())
    nodes = root.findall(f"./Product[@type='{product}']")
    fields = [child.tag for child in nodes[0]] if len(nodes)==1 else []
    if (len(nodes) != 1 or nodes[0].attrib != {"type":product}
            or len(fields)!=len(set(fields)) or set(fields)-{"Model","Engine","ModelParameters","EngineParameters"}
            or (nodes[0].findtext("Model"), nodes[0].findtext("Engine")) != (model, engine)
            or any(child.attrib or len(child) for child in nodes[0])
            or any((n.text or "").strip()
                   for field in ("ModelParameters", "EngineParameters") for n in nodes[0].findall(field))):
        raise UnsupportedInputError(f"unsupported selected {product} market engine")
