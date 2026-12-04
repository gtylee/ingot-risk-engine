"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping, Sequence
import re
import xml.etree.ElementTree as ET
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.adapters.ore_input import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
from .curves import _curve_quote_ids


def _selected_mappings(request: RunRequest) -> tuple[dict[str, str], dict[str, str], dict[tuple[str, str], str]]:
    root = ET.parse(request.market_config_file).getroot()
    config = request.market_configuration
    discounts: dict[str, str] = {}
    forwards: dict[str, str] = {}
    spots: dict[tuple[str, str], str] = {}
    for section, target in (("DiscountingCurves", discounts), ("IndexForwardingCurves", forwards)):
        node = root.find(f"./{section}[@id='{config}']")
        if node is None:
            continue
        for child in node:
            key = child.attrib.get("currency") if section == "DiscountingCurves" else child.attrib.get("name")
            ref = (child.text or "").strip()
            if not key or not ref.startswith("Yield/"):
                continue
            if key in target:
                raise ValueError(f"duplicate {section} mapping for {key!r} in {config!r}")
            parts = ref.split("/")
            if len(parts) != 3 or not parts[1] or not parts[2]:
                raise UnsupportedInputError(f"unsupported curve reference {ref!r}")
            target[key.upper() if section == "DiscountingCurves" else key] = parts[2]
    spot_node = root.find(f"./FxSpots[@id='{config}']")
    if spot_node is not None:
        for child in spot_node.findall("./FxSpot"):
            pair = (child.attrib.get("pair") or "").strip().upper()
            ref = (child.text or "").strip()
            if len(pair) != 6 or not pair.isalpha() or not ref:
                raise UnsupportedInputError(f"invalid FX spot mapping {ET.tostring(child, encoding='unicode')}")
            key = (pair[:3], pair[3:])
            if key in spots:
                raise ValueError(f"duplicate FX spot mapping {pair!r}")
            spots[key] = ref
    return discounts, forwards, spots


def load_market_snapshot(request: RunRequest) -> MarketSnapshot:
    """Read only the selected configuration's raw quotes, mappings and fixings.

    The snapshot is the immutable boundary between source files and curve
    construction. Quotes for unrelated configurations are not silently mixed
    into the selected market.
    """
    discounts, forwards, spot_refs = _selected_mappings(request)
    curve_specs = _curve_quote_ids(request)
    raw: dict[str, float] = {}
    asof_text = request.context.asof.strftime("%Y%m%d")
    for line_no, line in enumerate(request.market_data_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"invalid market record on line {line_no}: expected date, quote id, value")
        qdate, qid, value_text = fields
        try:
            qdate_obj = datetime.strptime(qdate, "%Y%m%d").date()
        except ValueError as exc:
            raise ValueError(f"invalid market date on line {line_no}: {qdate!r}") from exc
        if qdate_obj.strftime("%Y%m%d") != qdate:
            raise ValueError(f"invalid market date on line {line_no}: {qdate!r}")
        if qdate != asof_text:
            continue
        if qid in raw:
            raise ValueError(f"duplicate market quote {qid!r} for {qdate}")
        try:
            value = float(value_text)
        except ValueError as exc:
            raise ValueError(f"invalid market quote on line {line_no}: {line!r}") from exc
        if not (-float("inf") < value < float("inf")):
            raise ValueError(f"non-finite market quote on line {line_no}: {line!r}")
        raw[qid] = value
    parsed_curves: dict[str, tuple[tuple[str, float], ...]] = {}
    for curve, specs in curve_specs.items():
        entries = []
        for qid, tenor, optional in specs:
            parts = qid.split("/")
            supported = ((parts[0].upper() == "ZERO" and len(parts) == 6)
                         or (parts[0].upper() == "MM" and len(parts) in (5, 6))
                         or (parts[0].upper() == "IR_SWAP" and len(parts) in (6, 7)))
            if not supported:
                raise UnsupportedInputError(f"unsupported curve quote identifier {qid!r}")
            if qid not in raw:
                if optional:
                    continue
                raise ValueError(f"missing raw quote {qid!r} required by curve {curve}")
            entries.append((qid, raw[qid]))
        parsed_curves[curve] = tuple(entries)
    spots: dict[tuple[str, str], float] = {}
    required_pairs = set()
    for trade in request.portfolio:
        if isinstance(trade, FXForward):
            for currency in (trade.bought_currency, trade.sold_currency):
                if currency != request.context.base_currency:
                    required_pairs.add((request.context.base_currency, currency))
                    required_pairs.add((currency, request.context.base_currency))
    required_spots = ((pair, qid) for pair, qid in spot_refs.items()
                      if pair in required_pairs)
    for pair, qid in required_spots:
        # ORE's FxSpot configuration refers to the internal FX/CCY1/CCY2
        # object, while raw market files carry the corresponding FX/RATE key.
        raw_id = qid if qid in raw else f"FX/RATE/{pair[0]}/{pair[1]}"
        if raw_id not in raw:
            raise ValueError(f"missing raw FX spot quote for {pair[0]}{pair[1]} ({raw_id})")
        value = raw[raw_id]
        if value <= 0:
            raise ValueError(f"FX spot {raw_id!r} must be positive")
        spots[pair] = value
    return MarketSnapshot(request.context.asof, request.context.base_currency, raw,
                          parsed_curves, discounts, forwards, spots)
