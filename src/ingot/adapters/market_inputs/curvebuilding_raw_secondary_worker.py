"""Isolated raw-input worker for secondary yield and BMA ratio curves."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawError,
    _period,
)
from ingot.adapters.market_inputs.curvebuilding_raw_secondary_config import (
    bma_definition,
    read_quotes,
    selected_curves,
    xml,
    zero_definition,
)
from ingot.market_builders.bma_ratio_curve import BmaRatioQuote, bootstrap_bma_ratio_curve
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.market_builders.zero_spread_curve import ZeroSpreadPoint, build_zero_spread_curve


def _read_regular(path: Path, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise CurveBuildingRawError(f"{label} must be a regular raw source file")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise CurveBuildingRawError(f"{label} source is unavailable") from exc


def _read_fixings(raw: bytes, *, asof: date, index_names: set[str]) -> dict[str, list[tuple[date, float]]]:
    result: dict[str, list[tuple[date, float]]] = {name: [] for name in index_names}
    seen: set[tuple[str, date]] = set()
    try:
        for line in raw.decode("utf-8").splitlines():
            fields = line.split()
            if len(fields) != 3 or fields[1] not in index_names:
                continue
            fixing_date = date.fromisoformat(fields[0])
            value = float(fields[2])
            if fixing_date <= asof:
                identity = (fields[1], fixing_date)
                if identity in seen:
                    raise CurveBuildingRawError(f"duplicate fixing for {fields[1]} on {fields[0]}")
                seen.add(identity)
                if not math.isfinite(value):
                    raise CurveBuildingRawError(f"invalid fixing for {fields[1]} on {fields[0]}")
                result[fields[1]].append((fixing_date, value))
    except (UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, CurveBuildingRawError):
            raise
        raise CurveBuildingRawError("raw fixing data is invalid") from exc
    return result


def _build(request: dict) -> dict:
    asof = date.fromisoformat(request["asof"])
    ql_asof = ql.Date.from_date(asof)
    curve_ids = tuple(request["curve_ids"])
    config_raw = _read_regular(Path(request["curve_config"]), "curveConfigFile")
    conventions_raw = _read_regular(Path(request["conventions"]), "conventionsFile")
    market_raw = _read_regular(Path(request["market_data"]), "marketDataFile")
    config = xml(config_raw, "curve configuration", "CurveConfiguration")
    conventions = xml(conventions_raw, "conventions", "Conventions")
    selected = selected_curves(config, curve_ids)

    zero_keys: set[str] = set()
    bma_keys: set[str] = set()
    for curve_id, node in selected.items():
        if node.findall("./Segments/ZeroSpread"):
            segment = node.find("./Segments/ZeroSpread")
            zero_keys.update((entry.text or "").strip() for entry in segment.findall("./Quotes/Quote"))
        elif node.findall("./Segments/Simple"):
            segment = node.find("./Segments/Simple")
            if (segment.findtext("Type") or "").strip() == "BMA Basis Swap":
                bma_keys.update((entry.text or "").strip() for entry in segment.findall("./Quotes/Quote"))
            else:
                raise CurveBuildingRawError(f"selected {curve_id} uses an unsupported segment type")
        else:
            raise CurveBuildingRawError(f"selected {curve_id} uses an unsupported curve segment")
    required_keys = zero_keys | bma_keys
    if not required_keys:
        raise CurveBuildingRawError("selected curves contain no supported market quotes")
    quotes = read_quotes(market_raw, required_keys, asof)

    dependencies: dict[str, ql.YieldTermStructure] = {}
    dependency_wire = []
    for item in request["dependencies"]:
        curve_id = item["curve_id"]
        nodes = DiscountCurveNodes(
            tuple(date.fromisoformat(day) for day in item["dates"]),
            tuple(item["discounts"]),
        )
        if nodes.dates[0] != asof:
            raise CurveBuildingRawError(f"dependency {curve_id} does not match the configured as-of date")
        if type(item["extrapolate"]) is not bool:
            raise CurveBuildingRawError("secondary dependency extrapolation policy is missing")
        dependencies[curve_id] = nodes.to_quantlib(
            day_counter(item["day_counter_name"]), extrapolate=item["extrapolate"])
        dependency_wire.append(item)
    if len(dependencies) != len(dependency_wire):
        raise CurveBuildingRawError("duplicate dependency curve IDs were provided")

    previous_date = ql.Settings.instance().evaluationDate
    previous_at_par = ql.IborCoupon.usingAtParCoupons()
    fixing_raw = None
    ql.Settings.instance().evaluationDate = ql_asof
    ql.IborCoupon.createAtParCoupons()
    try:
        pending = dict(selected)
        zero_specs = []
        zero_evidence = []
        bma_nodes = []
        bma_evidence = []
        bma_bindings = []
        while pending:
            progressed = False
            for curve_id, node in tuple(pending.items()):
                if node.findall("./Segments/ZeroSpread"):
                    definition, references = zero_definition(
                        curve_id, node, conventions, quotes, asof
                    )
                    if not references <= dependencies.keys():
                        waiting_for = sorted(references - dependencies.keys())
                        if waiting_for[0] in pending:
                            continue
                        raise CurveBuildingRawError(
                            f"required reference curve {waiting_for[0]} was not supplied"
                        )
                    reference_curve = dependencies[definition["reference_curve_id"]]
                    resolved_points = tuple(
                        ZeroSpreadPoint(
                            date.fromisoformat(row["maturity"]), float(row["spread"])
                        )
                        for row in definition["quotes"]
                    )
                    dependencies[curve_id] = build_zero_spread_curve(
                        reference_curve,
                        resolved_points,
                        compounding=definition["compounding"],
                        frequency=definition["frequency"],
                    )
                    zero_specs.append(definition)
                    zero_evidence.extend(definition["quotes"])
                    pending.pop(curve_id)
                    progressed = True
                    continue

                (
                    definition,
                    references,
                    index_id,
                    bma_index_id,
                    index_period,
                    bma_schedule_convention,
                ) = bma_definition(curve_id, node, conventions, quotes)
                if not references <= dependencies.keys():
                    waiting_for = sorted(references - dependencies.keys())
                    if all(reference in pending for reference in waiting_for):
                        continue
                    raise CurveBuildingRawError(
                        f"required BMA dependency curve {waiting_for[0]} was not supplied"
                    )
                if request.get("fixings") is None:
                    raise CurveBuildingRawError("BMA ratio construction requires the raw fixing source")
                fixing_raw = _read_regular(Path(request["fixings"]), "fixingsFile")
                fixing_values = _read_fixings(
                    fixing_raw,
                    asof=asof,
                    index_names={index_id, bma_index_id},
                )
                bma_index = ql.BMAIndex()
                libor_index = make_index(index_id)
                for fixing_date, value in fixing_values[bma_index_id]:
                    bma_index.addFixing(ql.Date.from_date(fixing_date), value, True)
                for fixing_date, value in fixing_values[index_id]:
                    libor_index.addFixing(ql.Date.from_date(fixing_date), value, True)

                ql_quotes = tuple(
                    BmaRatioQuote(
                        row["quote_key"],
                        _period(row["bma_period"]),
                        _period(row["tenor"]),
                        float(row["ratio"]),
                    )
                    for row in definition["quotes"]
                )
                curve, pillars = bootstrap_bma_ratio_curve(
                    ql_asof,
                    ql_quotes,
                    discount_curve=dependencies[definition["discount_curve_id"]],
                    projection_curve=dependencies[definition["projection_curve_id"]],
                    index=make_index(
                        index_id, forwarding_curve=dependencies[definition["projection_curve_id"]],
                    ),
                    bma_settlement_days=bma_index.fixingDays(),
                    index_settlement_days=definition["index_settlement_days"],
                    index_payment_period=definition["index_payment_period"],
                    bma_schedule_convention=bma_schedule_convention,
                    payment_terms=definition["payment_terms"],
                )
                curve.enableExtrapolation()
                dependencies[curve_id] = curve
                terms = definition["payment_terms"]
                bma_calendar = bma_index.fixingCalendar().name()
                bma_bindings.append({
                    "curve_id": curve_id,
                    "discount_curve_id": definition["discount_curve_id"],
                    "projection_curve_id": definition["projection_curve_id"],
                    "index_id": index_id,
                    "index_settlement_days": definition["index_settlement_days"],
                    "index_payment_period": str(definition["index_payment_period"]),
                    "index_payment_calendar": (terms.index_payment_calendar.name()
                                               if terms else libor_index.fixingCalendar().name()),
                    "index_payment_convention": terms.index_payment_convention if terms else ql.Following,
                    "index_payment_lag": terms.index_payment_lag if terms else 0,
                    "overnight_lockout_days": terms.overnight_lockout_days if terms else 0,
                    "requested_bma_payment_calendar": terms.bma_payment_calendar.name() if terms else bma_calendar,
                    "requested_bma_payment_convention": terms.bma_payment_convention if terms else ql.Following,
                    "requested_bma_payment_lag": terms.bma_payment_lag if terms else 0,
                    "effective_bma_payment_calendar": bma_calendar,
                    "effective_bma_payment_convention": ql.Following,
                    "effective_bma_payment_lag": 0,
                })
                bma_nodes.append(
                    {
                        "curve_id": curve_id,
                        "nodes": [
                            [
                                date(value.year(), value.month(), value.dayOfMonth()).isoformat(),
                                float(discount),
                            ]
                            for value, discount in zip(curve.dates(), curve.discounts())
                        ],
                    }
                )
                bma_evidence.extend(
                    {
                        "curve_id": curve_id,
                        "quote_key": pillar.quote_key,
                        "quote": pillar.quote,
                        "maturity": pillar.maturity.isoformat(),
                        "implied_quote": pillar.implied_quote,
                        "residual": pillar.residual,
                    }
                    for pillar in pillars
                )
                pending.pop(curve_id)
                progressed = True
            if not progressed:
                raise CurveBuildingRawError("selected secondary curves contain a dependency cycle")
    finally:
        if previous_date.serialNumber() > 0:
            ql.Settings.instance().evaluationDate = previous_date
        if previous_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()

    hashes = [
        ("curveConfigFile", sha256(config_raw).hexdigest()),
        ("conventionsFile", sha256(conventions_raw).hexdigest()),
        ("marketDataFile", sha256(market_raw).hexdigest()),
    ]
    if fixing_raw is not None:
        hashes.append(("fixingsFile", sha256(fixing_raw).hexdigest()))
    return {
        "asof": asof.isoformat(),
        "curve_ids": curve_ids,
        "dependencies": dependency_wire,
        "zero_spread_specs": zero_specs,
        "bootstrapped_curve_nodes": bma_nodes,
        "zero_spread_quotes": zero_evidence,
        "bma_pillars": bma_evidence,
        "bma_bindings": bma_bindings,
        "source_sha256": hashes,
    }


def _worker() -> None:
    try:
        print(json.dumps(_build(json.load(sys.stdin))))
    except CurveBuildingRawError:
        raise


if __name__ == "__main__" and sys.argv[1:] == []:
    try:
        _worker()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None
