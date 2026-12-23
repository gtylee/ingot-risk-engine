"""Selected source quote closure and ordered dependent helper curve builds."""
from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from typing import Iterator, Mapping

from ingot.adapters.market_inputs.inventory_sources import InventorySources

from ingot.domain import RunRequest
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows
from ingot.market_builders.compounded_tenor_basis_curve import build_compounded_tenor_basis_curve
from ingot.adapters.risk_inputs.plain_tenor_basis_curve import is_plain_tenor_basis, build_plain_tenor_basis_curve
from ingot.market_types import MarketSnapshot, ResolvedMarketRole
from ingot.sensitivity.types import UnsupportedSensitivityError


def _strict_quote_records(_path, text: str) -> Iterator[tuple[str, str, float]]:
    dates: dict[str, str] = {}
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise UnsupportedSensitivityError(f"invalid selected market quote record on line {line_no}")
        qdate, quote_id, raw_value = fields
        try:
            if qdate not in dates:
                dates[qdate] = datetime.strptime(qdate, "%Y%m%d").date().strftime("%Y%m%d")
            value = float(raw_value)
        except ValueError as exc:
            raise UnsupportedSensitivityError(f"invalid selected market quote on line {line_no}") from exc
        if dates[qdate] != qdate:
            raise UnsupportedSensitivityError(f"invalid selected market quote date on line {line_no}")
        yield qdate, quote_id, value


def load_quote_values(request: RunRequest, quote_ids: set[str], discounts: Mapping[str, str],
                      role: ResolvedMarketRole, specs, *,
                      sources: InventorySources | None = None) -> MarketSnapshot:
    """Read only the quotes resolved by the selected curve dependency closure."""
    if not quote_ids:
        raise UnsupportedSensitivityError("selected curve dependency closure has no raw quotes")
    raw: dict[str, float] = {}
    asof_text = request.context.asof.strftime("%Y%m%d")
    path = request.market_data_file
    records = (_strict_quote_records(path, path.read_text(encoding="utf-8"))
               if sources is None else sources.quote_records(path, _strict_quote_records))
    for qdate, quote_id, value in records:
        if quote_id not in quote_ids or qdate != asof_text:
            continue
        if quote_id in raw:
            raise UnsupportedSensitivityError(f"selected market quote {quote_id!r} is duplicated")
        if not isfinite(value):
            raise UnsupportedSensitivityError(f"selected market quote {quote_id!r} is non-finite")
        raw[quote_id] = value
    missing = quote_ids.difference(raw)
    # Only explicitly optional helper quotes may be absent from a selected curve.
    optional = {item.quote_id for spec in specs.values() for item in spec.quote_specs if item.optional}
    missing_required = missing.difference(optional)
    if missing_required:
        raise UnsupportedSensitivityError(f"selected market quote {sorted(missing_required)[0]!r} is missing")
    source_paths = {
        "curve_config_file": request.curve_config_file,
        "conventions_file": request.conventions_file,
        "market_config_file": request.market_config_file,
        "market_data_file": path,
    }
    hashes = {name: (sha256(file.read_bytes()).hexdigest() if sources is None
                     else sources.bind(file, name).sha256)
              for name, file in source_paths.items()}
    if request.fixing_data_file is not None:
        hashes["fixing_data_file"] = sha256(request.fixing_data_file.read_bytes()).hexdigest()
    overrides = {}
    for spec in specs.values():
        overrides.update(spec.index_overrides)
    return MarketSnapshot(
        request.context.asof, request.context.base_currency, raw, {}, discounts, {}, {},
        role, {}, {}, hashes, overrides, {}, {},
    )


def _required_dependencies(spec):
    needs = {spec.discount_curve_id} if spec.discount_curve_id else set()
    for segment in spec.helper_segments:
        if segment.segment_type == "Tenor Basis Swap":
            needs.update(key for key in (segment.projection_curve_pay, segment.projection_curve_receive) if key)
    needs.discard(spec.curve_id)
    if None in needs or "" in needs:
        raise UnsupportedSensitivityError("selected helper curve lacks a configured dependency")
    return needs


def build_dependencies(asof: date, specs, quote_values: Mapping[str, float]):
    pending = set(specs)
    curves = {}
    pillars: dict[str, tuple[HelperPillar, ...]] = {}
    required = {key: _required_dependencies(spec) for key,spec in specs.items()}
    while pending:
        ready = sorted(key for key in pending if required[key] <= curves.keys())
        if not ready:
            raise UnsupportedSensitivityError("selected helper curve dependencies contain a cycle or missing node")
        for curve_id in ready:
            spec = specs[curve_id]
            dependencies = {key: curves[key] for key in required[curve_id]}
            configured_quotes = {item.quote_id: quote_values[item.quote_id]
                                 for item in spec.quote_specs if item.quote_id in quote_values}
            if is_plain_tenor_basis(spec):
                curve, evidence = build_plain_tenor_basis_curve(asof,spec,configured_quotes,dependencies)
            elif any(s.segment_type == "Tenor Basis Swap" for s in spec.helper_segments):
                curve, evidence = build_compounded_tenor_basis_curve(asof, spec, configured_quotes, dependencies)
            else:
                closure = build_helper_curve_with_cashflows(
                    asof, spec, configured_quotes, dependency_curves=dependencies)
                curve, evidence = closure.curve, closure.pillars
            curves[curve_id] = curve
            pillars[curve_id] = evidence
            pending.remove(curve_id)
    return curves, pillars
