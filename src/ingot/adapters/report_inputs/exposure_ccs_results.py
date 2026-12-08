"""Computed ORE-format reports for the original Exposure CCS portfolio.

The adapter first prices the unchanged source portfolio through the bounded
Exposure market path. It then maps those valued coupons and principal events
to ORE's deterministic additional-results and cashflow report schemas.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from math import isclose, isfinite
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import (
    CCSValuedFlow,
    ExposureCCSDiagnostic,
    price_original_exposure_ccs,
)
from ingot.conventions.indices import make_index
from ingot.products.ccs import (
    CCSContract,
    CCSContractBook,
    CCSCoupon,
    CCSPrincipalEvent,
)
from ingot.adapters.product_inputs.ore_ccs import UnsupportedCCSContract, compile_exposure_ccs
from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathValues
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.reports.ore_request import OreReportRequestError
from ingot.adapters.report_inputs.exposure_ccs_types import ExposureCCSReportError

def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)

def _source_analytics(root: ET.Element):
    try:
        request = read_ore_report_request(root)
        active = request.active_by_name
        npv = active.get("npv")
        cashflow = active.get("cashflow")
        if npv is None or cashflow is None:
            raise ExposureCCSReportError(
                "raw CCS request must enable NPV additionalResults and cashflow reports")
        if (npv.parameter("additionalResults") != "Y"
                or npv.parameter("additionalResultsReportPrecision") != "12"):
            raise ExposureCCSReportError(
                "raw CCS request must enable NPV additionalResults and cashflow reports")
        if request.base_currency != "EUR":
            raise ExposureCCSReportError(
                f"the pinned Exposure CCS report route supports only EUR base currency, "
                f"not {request.base_currency!r}"
            )
        if (npv.output_file("npv.csv") != "npv.csv"
                or cashflow.output_file("flows.csv") != "flows.csv"):
            raise ExposureCCSReportError("raw CCS report output names differ from the pinned contract")
        return request
    except OreReportRequestError as exc:
        raise ExposureCCSReportError(str(exc)) from exc

def _source_asof(root: ET.Element) -> date:
    nodes = root.findall("./Setup/Parameter[@name='asofDate']")
    if len(nodes) != 1 or not (nodes[0].text or "").strip():
        raise ExposureCCSReportError("raw CCS entrypoint must select one as-of date")
    try:
        value = date.fromisoformat(nodes[0].text.strip())
    except ValueError as exc:
        raise ExposureCCSReportError("raw CCS as-of date is invalid") from exc
    if value != date(2016, 2, 5):
        raise ExposureCCSReportError("only the pinned original Exposure CCS as-of date is supported")
    return value

def _source_day_counters(portfolio_xml: bytes, book: CCSContractBook
                         ) -> Mapping[tuple[str, int], ql.DayCounter]:
    try:
        root = ET.fromstring(portfolio_xml)
    except ET.ParseError as exc:
        raise ExposureCCSReportError("pinned CCS portfolio XML is invalid") from exc
    counters: dict[tuple[str, int], ql.DayCounter] = {}
    contracts = {contract.trade_id: contract for contract in book.contracts}
    source_trades = [node for node in root.findall("./Trade") if node.get("id") in contracts]
    if tuple(node.get("id", "") for node in source_trades) != tuple(contracts):
        raise ExposureCCSReportError("source CCS trade order or membership changed")
    for trade_node in source_trades:
        trade_id = trade_node.get("id", "")
        legs = trade_node.findall("./SwapData/LegData")
        if len(legs) != 2:
            raise ExposureCCSReportError(f"source CCS trade {trade_id} must have two legs")
        contract = contracts[trade_id]
        for leg_no, leg in enumerate(legs):
            try:
                day_counter = (leg.findtext("./DayCounter") or "").strip()
                currency = (leg.findtext("./Currency") or "").strip()
                payer = (leg.findtext("./Payer") or "").strip().lower()
                expected_coupon = next(c for c in contract.coupons if c.leg_no == leg_no)
                if (currency != expected_coupon.currency or payer != str(expected_coupon.payer).lower()
                        or (day_counter not in {"A360", "ACT/ACT"})):
                    raise ExposureCCSReportError(f"source CCS leg metadata differs for {trade_id}:{leg_no}")
                counters[(trade_id, leg_no)] = (
                    ql.Actual360() if day_counter == "A360"
                    else ql.ActualActual(ql.ActualActual.ISDA)
                )
            except (AttributeError, StopIteration) as exc:
                raise ExposureCCSReportError(f"incomplete source CCS leg {trade_id}:{leg_no}") from exc
    return counters

def _coupon_notional(coupon: CCSCoupon, flow: CCSValuedFlow) -> float:
    if coupon.fixed_notional is not None:
        return coupon.fixed_notional
    if coupon.reset_notional is None or flow.source_fx_quote is None:
        raise ExposureCCSReportError(f"missing computed FX reset notional for {flow.flow_id}")
    value = coupon.reset_notional.amount(flow.source_fx_quote)
    if not isfinite(value) or value <= 0:
        raise ExposureCCSReportError(f"invalid computed FX reset notional for {flow.flow_id}")
    return value

def _accrued_amount(coupon: CCSCoupon, day_counter: ql.DayCounter,
                    notional: float, rate: float, asof: date) -> float:
    if asof <= coupon.accrual_start:
        return 0.0
    through = min(asof, coupon.accrual_end)
    elapsed = float(day_counter.yearFraction(_ql_date(coupon.accrual_start), _ql_date(through)))
    return (-1.0 if coupon.payer else 1.0) * notional * rate * elapsed

def _principal_fixing(event: CCSPrincipalEvent, flow: CCSValuedFlow
                      ) -> tuple[date | None, float | None]:
    if event.reset_notional is None:
        return None, None
    if flow.source_fx_quote is None or flow.source_fx_quote <= 0:
        raise ExposureCCSReportError(f"missing positive reset FX value for {flow.flow_id}")
    # Native FX reset rows report the resolved foreign-to-domestic index.
    reset = event.reset_notional
    resolved = (flow.source_fx_quote if reset.fx_base_currency == reset.foreign_currency
                else 1.0 / flow.source_fx_quote)
    return reset.fixing_date, resolved

def _additional_result_manifest(leg_types: Mapping[int, str]) -> dict[str, str]:
    """Exact pinned Trade::additionalData keys and scalar types for original CCS swaps."""
    manifest = {
        "startDate": "string",
        "isdaAssetClass": "string",
        "isdaBaseProduct": "string",
        "isdaSubProduct": "string",
        "isdaTransaction": "string",
        "PricingConfigProductType": "string",
        "PricingConfigModel": "string",
        "PricingConfigEngine": "string",
    }
    if set(leg_types) != {0, 1}:
        raise ExposureCCSReportError("original CCS report requires exactly two source legs")
    for leg_no, leg_type in sorted(leg_types.items()):
        if leg_type not in {"Fixed", "Floating"}:
            raise ExposureCCSReportError(f"unsupported original CCS leg type {leg_type!r}")
        label = leg_no + 1
        manifest.update({
            f"legType[{label}]": "string",
            f"isPayer[{label}]": "bool",
            f"notionalCurrency[{label}]": "string",
            f"legNPV[{label}]": "double",
            f"legNPVCCY[{label}]": "double",
            f"originalNotional[{label}]": "double",
            f"amount[{label}]": "double",
            f"paymentDate[{label}]": "string",
            f"currentNotional[{label}]": "double",
            f"rate[{label}]": "double",
        })
        if leg_type == "Floating":
            manifest[f"index[{label}]"] = "string"
            manifest[f"spread[{label}]"] = "double"
    return manifest

def _additional_results(
    contract: CCSContract,
    contract_flows: tuple[CCSValuedFlow, ...],
    asof: date,
) -> NativeAdditionalResultSet:
    by_id = {flow.flow_id: flow for flow in contract_flows}
    if len(by_id) != len(contract_flows):
        raise ExposureCCSReportError(f"duplicate computed CCS flow for {contract.trade_id}")

    source_leg_types: dict[int, str] = {}
    source_currencies: dict[int, str] = {}
    leg_flows: dict[int, list[CCSValuedFlow]] = {0: [], 1: []}
    for coupon in contract.coupons:
        source_leg_types[coupon.leg_no] = "Floating" if coupon.index else "Fixed"
        source_currencies[coupon.leg_no] = coupon.currency
        flow = by_id.get(f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon")
        if flow is None:
            if coupon.payment_date > asof:
                raise ExposureCCSReportError(f"computed coupon missing for {contract.trade_id}:{coupon.leg_no}:{coupon.number}")
            continue
        leg_flows[coupon.leg_no].append(flow)
    for event in contract.principal_events:
        flow = by_id.get(event.event_id)
        if flow is not None:
            leg_flows[event.leg_no].append(flow)

    npv_currency = contract.currencies[0]
    factors = {flow.fx_local_to_eur for flow in contract_flows if flow.currency == npv_currency}
    if not factors:
        raise ExposureCCSReportError(f"no computed {npv_currency} flow anchors {contract.trade_id} NPV currency")
    npv_to_eur = next(iter(factors))
    if any(not isclose(value, npv_to_eur, rel_tol=1e-12, abs_tol=1e-14) for value in factors):
        raise ExposureCCSReportError("source NPV-currency FX differs across computed cashflows")

    fields: dict[str, NativeAdditionalResult] = {}

    def put(key: str, kind: str, value: object) -> None:
        if key in fields:
            raise ExposureCCSReportError(f"duplicate native additional result {key}")
        fields[key] = NativeAdditionalResult(kind, value)

    first_coupons: dict[int, CCSCoupon] = {}
    for leg_no in (0, 1):
        candidates = [coupon for coupon in contract.coupons
                      if coupon.leg_no == leg_no and coupon.accrual_end > asof]
        if not candidates:
            raise ExposureCCSReportError(f"no future coupon supports native leg results for {contract.trade_id}:{leg_no}")
        first_coupons[leg_no] = min(candidates, key=lambda c: (c.accrual_end, c.number))

    start_date = min(coupon.accrual_start for coupon in contract.coupons)
    put("startDate", "string", start_date.isoformat())
    put("isdaAssetClass", "string", "Interest Rate")
    # Native Swap::build sets taxonomy before classifying leg currencies;
    # the initial isXCCY_ flag is false. Preserve that report wire contract,
    # not the initial label as the pricing-engine product classification.
    put("isdaBaseProduct", "string", "IR Swap")
    subtype = "Basis" if set(source_leg_types.values()) == {"Floating"} else "Fixed Float"
    put("isdaSubProduct", "string", subtype)
    put("isdaTransaction", "string", "")
    put("PricingConfigProductType", "string", "CrossCurrencySwap")
    put("PricingConfigModel", "string", "DiscountedCashflows")
    put("PricingConfigEngine", "string", "DiscountingCrossCurrencySwapEngine")

    for leg_no in (0, 1):
        label = leg_no + 1
        leg_type = source_leg_types[leg_no]
        currency = source_currencies[leg_no]
        coupon = first_coupons[leg_no]
        coupon_flow = by_id.get(f"{contract.trade_id}:{leg_no}:{coupon.number}:coupon")
        if coupon_flow is None or coupon_flow.rate is None:
            raise ExposureCCSReportError(f"native leg {label} has no computed first coupon")
        notional = _coupon_notional(coupon, coupon_flow)
        put(f"legType[{label}]", "string", leg_type)
        put(f"isPayer[{label}]", "bool", coupon.payer)
        put(f"notionalCurrency[{label}]", "string", currency)
        # CurrencySwap::legNPV is in the trade's NPV currency; legNPVCCY is local.
        local_pv = sum(flow.signed_amount_local * flow.discount_factor
                       for flow in leg_flows[leg_no])
        base_pv = sum(flow.present_value_eur for flow in leg_flows[leg_no]) / npv_to_eur
        put(f"legNPV[{label}]", "double", base_pv)
        put(f"legNPVCCY[{label}]", "double", local_pv)
        raw_amount = coupon_flow.signed_amount_local * (-1.0 if coupon.payer else 1.0)
        put(f"amount[{label}]", "double", raw_amount)
        put(f"paymentDate[{label}]", "string", coupon.payment_date.isoformat())
        put(f"currentNotional[{label}]", "double", notional)
        put(f"rate[{label}]", "double", coupon_flow.rate)
        if coupon.index is not None:
            put(f"index[{label}]", "string", make_index(coupon.index).name())
            put(f"spread[{label}]", "double", coupon.spread)

        original_coupons = [c for c in contract.coupons if c.leg_no == leg_no]
        if not original_coupons:
            raise ExposureCCSReportError(f"source leg {label} has no original coupon")
        original_coupon = min(original_coupons, key=lambda c: c.number)
        original_flow = by_id.get(
            f"{contract.trade_id}:{leg_no}:{original_coupon.number}:coupon")
        if original_coupon.fixed_notional is not None:
            original_notional = original_coupon.fixed_notional
        elif original_flow is not None:
            original_notional = _coupon_notional(original_coupon, original_flow)
        else:
            raise ExposureCCSReportError(f"original notional is unresolved for {contract.trade_id}:{label}")
        put(f"originalNotional[{label}]", "double", original_notional)

    expected_manifest = _additional_result_manifest(source_leg_types)
    actual_manifest = {key: result.result_type for key, result in fields.items()}
    if actual_manifest != expected_manifest:
        missing = sorted(set(expected_manifest) - set(actual_manifest))
        unexpected = sorted(set(actual_manifest) - set(expected_manifest))
        wrong_types = sorted(key for key in set(actual_manifest) & set(expected_manifest)
                             if actual_manifest[key] != expected_manifest[key])
        raise ExposureCCSReportError(
            f"native CCS additional-results manifest mismatch; missing={missing}, "
            f"unexpected={unexpected}, wrong_types={wrong_types}"
        )
    return NativeAdditionalResultSet(contract.trade_id, fields, {})
