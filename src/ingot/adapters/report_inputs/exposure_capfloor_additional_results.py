"""Source-bound CapFloor NPV additional-results and separate scenario inputs.

This module adapts the original USD Exposure raw-pricing diagnostic into the
typed ORE report contract. It does not read saved report values at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.exposure import TradeMarkCube
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.adapters.product_inputs.raw_capfloor import RawUsdCapFloorCase, RawUsdCapFloorTrade, read_raw_usd_capfloor_case
from ingot.adapters.product_inputs.raw_capfloor_pricing import (
    RawCapFloorPricingDiagnostic, RawCapFloorTradePrice, price_original_exposure_capfloors,
)
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_configured_additional_results)
from ingot.simulation import LGMParams, ScenarioPaths


_TRADE_SCALAR_TYPES = {
    "PricingConfigEngine": "string",
    "PricingConfigModel": "string",
    "PricingConfigProductType": "vector_string",
    "startDate": "string",
    "isdaAssetClass": "string",
    "isdaBaseProduct": "string",
    "isdaSubProduct": "string",
    "isdaTransaction": "string",
    "legType": "string",
    "isPayer": "bool",
    "notionalCurrency": "string",
    "currentNotional": "double",
    "originalNotional": "double",
    "index": "string",
}
_TRADE_VECTOR_TYPES = {
    "amounts": "vector_double",
    "paymentDates": "vector_date",
    "currentNotionals": "vector_double",
    "rates": "vector_double",
    "fixingDates": "vector_date",
    "indexFixings": "vector_double",
    "spreads": "vector_double",
    "caps": "vector_double",
    "effectiveCaps": "vector_double",
    "capletVols": "vector_double",
    "capletAmounts": "vector_double",
    "effectiveCapletVols": "vector_double",
    "floors": "vector_double",
    "effectiveFloors": "vector_double",
    "floorletVols": "vector_double",
    "floorletAmounts": "vector_double",
    "effectiveFloorletVols": "vector_double",
}
_REQUIRED_TRADE_FIELDS = frozenset(_TRADE_SCALAR_TYPES) | frozenset({
    "amounts", "paymentDates", "currentNotionals", "rates", "fixingDates",
    "indexFixings", "spreads",
})


@dataclass(frozen=True, slots=True)
class ExposureCapFloorAdditionalReport:
    """Computed raw prices and source-typed fields for the separate NPV report."""

    pricing: RawCapFloorPricingDiagnostic
    result_sets: tuple[NativeAdditionalResultSet, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.pricing, RawCapFloorPricingDiagnostic)
                or self.pricing.scope != "original_contracts_source_market_deterministic_pricing_only"):
            raise ValueError("source-bound deterministic cap/floor pricing is required")
        priced_ids = tuple(trade.trade_id for trade in self.pricing.trades)
        result_sets = tuple(self.result_sets)
        result_ids = tuple(row.trade_id for row in result_sets
                           if isinstance(row, NativeAdditionalResultSet))
        if (not result_sets or len(priced_ids) != len(set(priced_ids))
                or len(result_ids) != len(result_sets)
                or len(result_ids) != len(set(result_ids))
                or any(not isinstance(row, NativeAdditionalResultSet)
                                   for row in result_sets)
                or set(result_ids) != set(priced_ids)):
            raise ValueError("additional-results rows must cover the computed raw cap/floor portfolio")
        allowed = frozenset(_TRADE_SCALAR_TYPES) | frozenset(_TRADE_VECTOR_TYPES)
        for row in result_sets:
            if row.instrument_results or row.coupon_results:
                raise ValueError("this CapFloor-as-Swap route has no source instrument or coupon result map")
            fields = set(row.trade_data)
            if not _REQUIRED_TRADE_FIELDS <= fields or fields - allowed:
                raise ValueError("CapFloor additional-results fields differ from the pinned source manifest")
            for key, value in row.trade_data.items():
                expected_type = _TRADE_SCALAR_TYPES.get(key, _TRADE_VECTOR_TYPES.get(key))
                if value.result_type != expected_type:
                    raise ValueError(f"CapFloor additional-results type differs for {key}")
                if value.preserve_empty_vector and key not in {
                    "effectiveCapletVols", "effectiveFloorletVols",
                }:
                    raise ValueError(
                        "empty-vector preservation is limited to source effective cap/floor volatility fields"
                    )
        object.__setattr__(self, "result_sets", result_sets)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _typed(kind: str, value: object) -> NativeAdditionalResult:
    return NativeAdditionalResult(kind, value)


def _swap_pricing_config(case: RawUsdCapFloorCase) -> tuple[str, str, tuple[str, ...]]:
    """Resolve the pinned default Swap builder used by ordinary floating caps."""
    root = ET.parse(case.source_paths[5]).getroot()
    products = root.findall("./Product[@type='Swap']")
    if len(products) != 1:
        raise ValueError("one selected Swap pricing-engine product is required for CapFloor-as-Swap")
    model = products[0].findall("./Model")
    engine = products[0].findall("./Engine")
    if (len(model) != 1 or len(engine) != 1
            or (model[0].text or "").strip() != "DiscountedCashflows"
            or (engine[0].text or "").strip() != "DiscountingSwapEngine"):
        raise ValueError("source cap/floor leg requires the selected DiscountingSwapEngine Swap builder")
    for tag in ("ModelParameters", "EngineParameters"):
        nodes = products[0].findall(f"./{tag}")
        if len(nodes) != 1 or len(nodes[0]):
            raise ValueError(f"source Swap {tag} must be empty for CapFloor-as-Swap")
    return "DiscountingSwapEngine", "DiscountedCashflows", ("CapFloor_as_Swap", "Swap")


def _raw_payer(case: RawUsdCapFloorCase, trade_id: str) -> bool:
    trades = [node for node in ET.parse(case.source_paths[1]).getroot().findall("./Trade")
              if node.get("id") == trade_id]
    payer = trades[0].findall("./CapFloorData/LegData/Payer") if len(trades) == 1 else []
    if len(payer) != 1 or (payer[0].text or "").strip().lower() != "true":
        raise ValueError("original Exposure additional-results adapter supports Payer=true only")
    return True


def _start_date(case: RawUsdCapFloorCase, trade: RawUsdCapFloorTrade) -> date:
    """Rebuild the first coupon accrual boundary used by CapFloor::additionalData."""
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = ql.Date.from_date(case.asof)
        ql.IborCoupon.createAtParCoupons()
        schedule = ql.Schedule(ql.Date.from_date(trade.start), ql.Date.from_date(trade.end),
            ql.Period("3M"), ql.UnitedStates(ql.UnitedStates.Settlement),
            ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        if len(schedule) < 2:
            raise ValueError("source floating cap/floor schedule needs at least one coupon period")
        return _date(schedule[0])
    finally:
        settings.evaluationDate = old_date
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def _option_rows(trade: RawUsdCapFloorTrade, priced: RawCapFloorTradePrice):
    """Pair source pricing rows with the cap/floor legs in pinned source order."""
    periods: dict[int, list] = {}
    for row in priced.rows:
        periods.setdefault(row.period, []).append(row)
    for period, rows in sorted(periods.items()):
        expected = int(trade.cap_strike is not None) + int(trade.floor_strike is not None)
        if len(rows) != expected:
            raise ValueError(f"raw optionlet row count differs for {trade.trade_id}/{period}")
        cursor = 0
        cap = None
        floor = None
        if trade.cap_strike is not None:
            cap = rows[cursor]
            cursor += 1
            if cap.strike != trade.cap_strike:
                raise ValueError(f"cap strike row differs for {trade.trade_id}/{period}")
        if trade.floor_strike is not None:
            floor = rows[cursor]
            if floor.strike != trade.floor_strike:
                raise ValueError(f"floor strike row differs for {trade.trade_id}/{period}")
        yield period, cap, floor


def _result_set(case: RawUsdCapFloorCase, trade: RawUsdCapFloorTrade,
                priced: RawCapFloorTradePrice,
                pricing_config: tuple[str, str, tuple[str, ...]]) -> NativeAdditionalResultSet:
    if priced.trade_id != trade.trade_id or priced.position != trade.position:
        raise ValueError("priced cap/floor trade identity differs from the raw portfolio")
    engine, model, product_types = pricing_config
    rows = tuple(_option_rows(trade, priced))
    if not rows:
        raise ValueError(f"no additional results exist for {trade.trade_id}")

    amounts: list[float] = []
    fixing_dates: list[date] = []
    payment_dates: list[date] = []
    current_notionals: list[float] = []
    rates: list[float] = []
    index_fixings: list[float] = []
    spreads: list[float] = []
    caps: list[float] = []
    effective_caps: list[float] = []
    caplet_vols: list[float] = []
    caplet_amounts: list[float] = []
    floors: list[float] = []
    effective_floors: list[float] = []
    floorlet_vols: list[float] = []
    floorlet_amounts: list[float] = []

    for _period, cap, floor in rows:
        reference = cap if cap is not None else floor
        assert reference is not None
        cap_rate = 0.0 if cap is None else cap.unit_option_value
        floor_rate = 0.0 if floor is None else floor.unit_option_value
        # StrippedCappedFlooredCoupon returns floor-cap for a collar, and the
        # long naked option rate for a cap or floor.
        rate = floor_rate - cap_rate if trade.option_type == "collar" else cap_rate + floor_rate
        amounts.append(rate * trade.notional * reference.accrual_fraction)
        fixing_dates.append(reference.fixing_date)
        payment_dates.append(reference.payment_date)
        current_notionals.append(trade.notional)
        rates.append(rate)
        index_fixings.append(reference.index_rate)
        spreads.append(0.0)

        if cap is not None and cap.fixing_date > case.asof:
            if cap.normal_vol is None:
                raise ValueError(f"future caplet volatility missing for {trade.trade_id}/{cap.period}")
            caps.append(trade.cap_strike)
            effective_caps.append(trade.cap_strike)
            caplet_vols.append(cap.normal_vol)
            caplet_amounts.append(cap_rate * trade.notional * cap.accrual_fraction)
        if floor is not None and floor.fixing_date > case.asof:
            if floor.normal_vol is None:
                raise ValueError(f"future floorlet volatility missing for {trade.trade_id}/{floor.period}")
            floors.append(trade.floor_strike)
            effective_floors.append(trade.floor_strike)
            floorlet_vols.append(floor.normal_vol)
            floorlet_amounts.append(floor_rate * trade.notional * floor.accrual_fraction)

    data: dict[str, NativeAdditionalResult] = {
        "PricingConfigEngine": _typed("string", engine),
        "PricingConfigModel": _typed("string", model),
        "PricingConfigProductType": _typed("vector_string", product_types),
        "startDate": _typed("string", _start_date(case, trade).isoformat()),
        "isdaAssetClass": _typed("string", "Interest Rate"),
        "isdaBaseProduct": _typed("string", "CapFloor"),
        "isdaSubProduct": _typed("string", ""),
        "isdaTransaction": _typed("string", ""),
        "legType": _typed("string", "Floating"),
        "isPayer": _typed("bool", _raw_payer(case, trade.trade_id)),
        "notionalCurrency": _typed("string", "USD"),
        "currentNotional": _typed("double", trade.notional),
        "originalNotional": _typed("double", trade.notional),
        "index": _typed("string", ql.USDLibor(ql.Period("3M")).name()),
        "amounts": _typed("vector_double", tuple(amounts)),
        "paymentDates": _typed("vector_date", tuple(payment_dates)),
        "currentNotionals": _typed("vector_double", tuple(current_notionals)),
        "rates": _typed("vector_double", tuple(rates)),
        "fixingDates": _typed("vector_date", tuple(fixing_dates)),
        "indexFixings": _typed("vector_double", tuple(index_fixings)),
        "spreads": _typed("vector_double", tuple(spreads)),
    }
    optional = (
        ("caps", "vector_double", caps),
        ("effectiveCaps", "vector_double", effective_caps),
        ("capletVols", "vector_double", caplet_vols),
        ("capletAmounts", "vector_double", caplet_amounts),
        ("floors", "vector_double", floors),
        ("effectiveFloors", "vector_double", effective_floors),
        ("floorletVols", "vector_double", floorlet_vols),
        ("floorletAmounts", "vector_double", floorlet_amounts),
    )
    for key, kind, values in optional:
        if values:
            if not all(isfinite(float(value)) for value in values):
                raise ValueError(f"nonfinite {key} in raw cap/floor results")
            data[key] = _typed(kind, tuple(values))
    if trade.cap_strike is not None:
        data["effectiveCapletVols"] = NativeAdditionalResult(
            "vector_double", (), preserve_empty_vector=True)
    if trade.floor_strike is not None:
        data["effectiveFloorletVols"] = NativeAdditionalResult(
            "vector_double", (), preserve_empty_vector=True)
    return NativeAdditionalResultSet(trade.trade_id, data, {}, multiplier=float(trade.position))


def build_exposure_capfloor_additional_results(
    ore_xml: str | Path,
    *, assembly: ExposureMarketAssembly | None = None,
) -> ExposureCapFloorAdditionalReport:
    """Price the raw portfolio on its resolved Exposure market, then adapt fields."""
    source = Path(ore_xml).resolve()
    case = read_raw_usd_capfloor_case(source)
    market = assembly or assemble_exposure_market(source, capfloor_case=case)
    pricing = price_original_exposure_capfloors(source, case=case, assembly=market)
    if pricing.asof != case.asof:
        raise ValueError("raw cap/floor pricing date differs from the selected portfolio")
    source_hashes = dict(pricing.source_sha256)
    for path, digest in zip(case.source_paths, case.source_sha256):
        if source_hashes.get(str(path)) != digest:
            raise ValueError("raw cap/floor pricing provenance differs from the selected input files")
    priced = {trade.trade_id: trade for trade in pricing.trades}
    if set(priced) != {trade.trade_id for trade in case.trades}:
        raise ValueError("raw cap/floor prices do not cover the selected portfolio")
    pricing_config = _swap_pricing_config(case)
    results = tuple(_result_set(case, trade, priced[trade.trade_id], pricing_config)
                    for trade in case.trades)
    return ExposureCapFloorAdditionalReport(pricing, results)


def render_exposure_capfloor_additional_results(
    ore_xml: str | Path, *, assembly: ExposureMarketAssembly | None = None,
) -> str:
    """Render only when the selected NPV analytic requests the extra report."""
    source = Path(ore_xml).resolve()
    config = parse_npv_report_config(source)
    report = build_exposure_capfloor_additional_results(source, assembly=assembly)
    return render_configured_additional_results(config, report.result_sets)


def build_exposure_capfloor_scenario_mark_cubes(
    assembly: ExposureMarketAssembly, paths: ScenarioPaths, params: LGMParams,
    *, historical_fixings: Mapping[date, float] | None = None,
) -> tuple[TradeMarkCube, ...]:
    """Keep bounded USD single-rate marks available as separate exposure inputs.

    Scenario marks are not serialized into additional_results.csv because the
    pinned deterministic CapFloor route defines no pathwise result fields.
    """
    from ingot.adapters.scenario_inputs.capfloor_types import capfloor_to_trade_mark_cube
    from ingot.adapters.scenario_inputs.capfloor_exposure import price_exposure_capfloor_paths
    values = price_exposure_capfloor_paths(
        assembly, paths, params, historical_fixings=historical_fixings)
    cubes = tuple(capfloor_to_trade_mark_cube(value) for value in values)
    if not cubes or len({trade_id for cube in cubes for trade_id in cube.trade_ids}) != len(cubes):
        raise ValueError("bounded cap/floor scenario inputs must have unique trade IDs")
    return cubes
