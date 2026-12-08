"""Selected source quote closure and ordered dependent helper curve builds."""
from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from typing import Mapping

from ingot.domain import RunRequest
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows
from ingot.market_types import MarketSnapshot, ResolvedMarketRole
from ingot.sensitivity.types import UnsupportedSensitivityError


def load_quote_values(request: RunRequest, quote_ids: set[str], discounts: Mapping[str, str],
                  role: ResolvedMarketRole, specs) -> MarketSnapshot:
    """Read only the quotes resolved by the selected curve dependency closure."""
    if not quote_ids:
        raise UnsupportedSensitivityError("selected curve dependency closure has no raw quotes")
    raw: dict[str, float] = {}
    asof_text = request.context.asof.strftime("%Y%m%d")
    for line_no, line in enumerate(request.market_data_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise UnsupportedSensitivityError(f"invalid selected market quote record on line {line_no}")
        qdate, quote_id, raw_value = fields
        try:
            parsed_date = datetime.strptime(qdate, "%Y%m%d").date()
            value = float(raw_value)
        except ValueError as exc:
            raise UnsupportedSensitivityError(f"invalid selected market quote on line {line_no}") from exc
        if parsed_date.strftime("%Y%m%d") != qdate:
            raise UnsupportedSensitivityError(f"invalid selected market quote date on line {line_no}")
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
    hashes = {
        "curve_config_file": sha256(request.curve_config_file.read_bytes()).hexdigest(),
        "conventions_file": sha256(request.conventions_file.read_bytes()).hexdigest(),
        "market_config_file": sha256(request.market_config_file.read_bytes()).hexdigest(),
        "market_data_file": sha256(request.market_data_file.read_bytes()).hexdigest(),
    }
    if request.fixing_data_file is not None:
        hashes["fixing_data_file"] = sha256(request.fixing_data_file.read_bytes()).hexdigest()
    overrides = {}
    for spec in specs.values():
        overrides.update(spec.index_overrides)
    return MarketSnapshot(
        request.context.asof, request.context.base_currency, raw, {}, discounts, {}, {},
        role, {}, {}, hashes, overrides, {}, {},
    )


def build_dependencies(asof: date, specs, quote_values: Mapping[str, float]):
    pending = set(specs)
    curves = {}
    pillars: dict[str, tuple[HelperPillar, ...]] = {}
    while pending:
        ready = []
        for curve_id in pending:
            spec = specs[curve_id]
            dependency = spec.discount_curve_id
            has_swap = any(segment.segment_type in {"FRA", "Swap"}
                           for segment in spec.helper_segments)
            if not has_swap or not dependency or dependency == curve_id or dependency in curves:
                ready.append(curve_id)
        if not ready:
            raise UnsupportedSensitivityError("selected helper curve dependencies contain a cycle or missing node")
        for curve_id in sorted(ready):
            spec = specs[curve_id]
            has_swap = any(segment.segment_type in {"FRA", "Swap"}
                           for segment in spec.helper_segments)
            dependencies = ({spec.discount_curve_id: curves[spec.discount_curve_id]}
                            if has_swap and spec.discount_curve_id != curve_id else {})
            configured_quotes = {item.quote_id: quote_values[item.quote_id]
                                 for item in spec.quote_specs if item.quote_id in quote_values}
            closure = build_helper_curve_with_cashflows(
                asof, spec, configured_quotes, dependency_curves=dependencies)
            curves[curve_id] = closure.curve
            pillars[curve_id] = closure.pillars
            pending.remove(curve_id)
    return curves, pillars
