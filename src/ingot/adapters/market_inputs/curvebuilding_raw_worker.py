"""Isolated raw-source bootstrap orchestration and subprocess protocol."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawClosure,
    CurveBuildingRawError,
    CurveBuildingRawPillar,
    CurveBuildingRawSources,
    _ASOF,
    _CONVENTIONS_SHA256,
    _DISCOUNT_RATIO_CONFIG_SHA256,
    _MARKET_SHA256,
    _SHARED_CURVE_CONFIG_SHA256,
    _as_date,
    _bootstrap,
    _series,
)
from ingot.adapters.market_inputs.curvebuilding_raw_validation import (
    _parse_curve_config,
    _quotes,
    _required_domestic_quotes,
    _source_bytes,
    _validate_conventions,
    _validate_curve_recipe,
    _validate_discount_ratio,
)
from ingot.adapters.market_inputs.curvebuilding_raw_cross_currency import _cross_currency_curves
from ingot.adapters.market_inputs.curvebuilding_raw_domestic import _domestic_helpers

def _build_in_process(sources: CurveBuildingRawSources) -> CurveBuildingRawClosure:
    if sources.asof != _ASOF:
        raise CurveBuildingRawError("only pinned 2016-02-05 CurveBuilding market data is supported")
    if sources.curve_config.is_symlink() or not sources.curve_config.is_file():
        raise CurveBuildingRawError("curveConfigFile must be a regular raw source file")
    curve_config_raw = sources.curve_config.read_bytes()
    curve_config_hash = sha256(curve_config_raw).hexdigest()
    if curve_config_hash == _DISCOUNT_RATIO_CONFIG_SHA256:
        recipe = "discount-ratio"
        domestic_ids = ("GBP1D", "GBP6M", "GBP3M")
    elif curve_config_hash == _SHARED_CURVE_CONFIG_SHA256:
        recipe = "consistency-ois"
        domestic_ids = ("GBP1D", "GBP6M", "GBP3M", "CHF1D", "CHF3M", "CHF6M", "JPY1D", "JPY6M")
    else:
        raise CurveBuildingRawError("curveConfigFile differs from both pinned raw CurveBuilding recipes")
    shared_curve_config_raw = _source_bytes(sources.shared_curve_config, "shared curveconfig.xml", _SHARED_CURVE_CONFIG_SHA256)
    conventions_raw = _source_bytes(sources.conventions, "conventionsFile", _CONVENTIONS_SHA256)
    market_raw = _source_bytes(sources.market_data, "marketDataFile", _MARKET_SHA256)
    _validate_conventions(conventions_raw)
    curves = _parse_curve_config(curve_config_raw)
    shared_curves = _parse_curve_config(shared_curve_config_raw)
    for curve_id in domestic_ids:
        _validate_curve_recipe(curves, curve_id)
        _validate_curve_recipe(shared_curves, curve_id)
    if recipe == "discount-ratio":
        _validate_discount_ratio(curves)
    required = _required_domestic_quotes(domestic_ids)
    if recipe == "discount-ratio":
        required.update({"FX/RATE/EUR/USD"})
        required.update(_series("FXFWD/RATE/EUR/USD/", ("3M", "6M", "9M", "12M")))
        required.update(_series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/", ("2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")))
        required.update(_series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/GBP/3M/", ("1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")))
    quote_values = _quotes(market_raw, required)

    ql.Settings.instance().evaluationDate = ql.Date(5, ql.February, 2016)
    ql.IborCoupon.createAtParCoupons()
    curves_built: dict[str, ql.YieldTermStructure] = {}
    pillars: list[CurveBuildingRawPillar] = []
    for curve_id in domestic_ids:
        discount_id = None if curve_id.endswith("1D") else curve_id[:3] + "1D"
        discount = curves_built.get(discount_id) if discount_id else None
        projection = curves_built.get("GBP6M") if curve_id == "GBP3M" else None
        entries = _domestic_helpers(curve_id, quote_values, discount, projection)
        curve, curve_pillars = _bootstrap(
            curve_id, entries, asof=ql.Date.from_date(sources.asof),
            day_counter=ql.Actual365Fixed(), extrapolate=True)
        curves_built[curve_id] = curve
        pillars.extend(curve_pillars)
    if recipe == "discount-ratio":
        cross_curves, cross_pillars = _cross_currency_curves(
            quote_values, sources.shared_curve_config, sources.conventions,
            sources.market_data, sources.asof, curves_built,
        )
        curves_built.update(cross_curves)
        pillars.extend(cross_pillars)

    node_data = []
    for curve_id, curve in curves_built.items():
        nodes = tuple((_as_date(day), float(value)) for day, value in zip(curve.dates(), curve.discounts()))
        node_data.append((curve_id, nodes))
    hashes = [
        ("curveConfigFile", curve_config_hash),
        ("sharedCurveConfigFile", sha256(shared_curve_config_raw).hexdigest()),
        ("conventionsFile", sha256(conventions_raw).hexdigest()),
        ("marketDataFile", sha256(market_raw).hexdigest()),
    ]
    return CurveBuildingRawClosure(sources.asof, tuple(node_data), tuple(pillars), tuple(hashes), recipe)

def build_curvebuilding_raw_curves(sources: CurveBuildingRawSources) -> CurveBuildingRawClosure:
    """Build pinned GBP/CHF/JPY recipes or the EUR/GBP discount-ratio branch.

    The worker isolates QuantLib global settings and returns only frozen curve
    nodes plus the helper quote repricing evidence.
    """
    request = json.dumps({
        "curve_config": str(sources.curve_config.resolve()),
        "shared_curve_config": str(sources.shared_curve_config.resolve()),
        "conventions": str(sources.conventions.resolve()),
        "market_data": str(sources.market_data.resolve()),
        "asof": sources.asof.isoformat(),
    })
    completed = subprocess.run(
        [sys.executable, "-m", "ingot.adapters.market_inputs.curvebuilding_raw", "--worker"],
        input=request, text=True, capture_output=True, timeout=90, check=False,
    )
    if completed.returncode:
        raise CurveBuildingRawError(completed.stderr.strip() or "raw CurveBuilding worker failed")
    try:
        data = json.loads(completed.stdout)
        pillars = tuple(
            CurveBuildingRawPillar(
                row["curve_id"], row["quote_key"], row["quote"],
                date.fromisoformat(row["maturity"]), row["implied_quote"], row["residual"],
            )
            for row in data["pillars"]
        )
        nodes = tuple(
            (curve_id, tuple((date.fromisoformat(day), value) for day, value in points))
            for curve_id, points in data["curve_nodes"]
        )
        return CurveBuildingRawClosure(
            date.fromisoformat(data["asof"]), nodes, pillars,
            tuple(tuple(item) for item in data["source_sha256"]), data["recipe"],
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CurveBuildingRawError("raw CurveBuilding worker returned an invalid closure") from exc

def _worker() -> None:
    data = json.load(sys.stdin)
    sources = CurveBuildingRawSources(
        Path(data["curve_config"]), Path(data["shared_curve_config"]),
        Path(data["conventions"]), Path(data["market_data"]), date.fromisoformat(data["asof"]),
    )
    result = _build_in_process(sources)
    print(json.dumps({
        "asof": result.asof.isoformat(),
        "recipe": result.recipe,
        "curve_nodes": [
            (curve_id, [(day.isoformat(), value) for day, value in values])
            for curve_id, values in result.curve_nodes
        ],
        "pillars": [
            {
                "curve_id": pillar.curve_id,
                "quote_key": pillar.quote_key,
                "quote": pillar.quote,
                "maturity": pillar.maturity.isoformat(),
                "implied_quote": pillar.implied_quote,
                "residual": pillar.residual,
            }
            for pillar in result.pillars
        ],
        "source_sha256": result.source_sha256,
    }))
