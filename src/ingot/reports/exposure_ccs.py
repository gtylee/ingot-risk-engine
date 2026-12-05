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

from ingot.products.exposure_ccs_pricing import (
    CCSValuedFlow,
    ExposureCCSDiagnostic,
    price_original_exposure_ccs,
)
from ingot.products.ore_ccs_contract import (
    CCSContract,
    CCSContractBook,
    CCSCoupon,
    CCSPrincipalEvent,
    UnsupportedCCSContract,
    compile_exposure_ccs,
)
from ingot.scenario_pricing.exposure_ccs_paths import ExposureCCSPathValues
from ingot.reports.additional_results import (
    NativeAdditionalResult,
    NativeAdditionalResultSet,
    render_native_additional_results,
)
from ingot.reports.ore_csv import FLOW_COLUMNS, NA, _csv


class ExposureCCSReportError(ValueError):
    """The raw CCS portfolio or requested deterministic reports are unsupported."""


_SCENARIO_LIMITATION = (
    "Existing resettable ExposureCCSPathValues may be attached and reused as pathwise marks; "
    "they are not converted to the original ORE scenario cube or native exposure/XVA reports."
)


@dataclass(frozen=True, slots=True)
class ExposureCCSCashflowRow:
    trade_id: str
    cashflow_no: int
    leg_no: int
    payment_date: date
    flow_type: str
    amount: float
    currency: str
    coupon: float | None
    accrual: float | None
    accrual_start: date | None
    accrual_end: date | None
    accrued_amount: float | None
    fixing_date: date | None
    fixing_value: float | None
    notional: float | None
    discount_factor: float
    present_value: float
    fx_local_to_eur: float
    present_value_eur: float
    base_currency: str = "EUR"

    def __post_init__(self) -> None:
        if not self.trade_id or self.cashflow_no < 1 or self.leg_no not in {0, 1, 2, 3}:
            raise ExposureCCSReportError("invalid original CCS cashflow identity")
        if self.flow_type not in {"Interest", "InterestProjected", "Notional"}:
            raise ExposureCCSReportError(f"unsupported original CCS flow type {self.flow_type!r}")
        numeric = (self.amount, self.discount_factor, self.present_value,
                   self.fx_local_to_eur, self.present_value_eur)
        if any(not isfinite(value) for value in numeric):
            raise ExposureCCSReportError("CCS cashflow report values must be finite")
        if self.discount_factor <= 0 or self.fx_local_to_eur <= 0:
            raise ExposureCCSReportError("CCS discount and FX factors must be positive")
        if not isclose(self.amount * self.discount_factor, self.present_value,
                       rel_tol=0.0, abs_tol=2e-8):
            raise ExposureCCSReportError("local present value does not match signed amount and discount")
        if not isclose(self.present_value * self.fx_local_to_eur, self.present_value_eur,
                       rel_tol=1e-12, abs_tol=2e-8):
            raise ExposureCCSReportError("base present value does not match local value and FX")


@dataclass(frozen=True, slots=True)
class ExposureCCSReportPopulation:
    """Source-bound computed CCS report rows, ready for serialization."""

    diagnostic: ExposureCCSDiagnostic
    source_sha256: tuple[tuple[str, str], ...]
    additional_results: tuple[NativeAdditionalResultSet, ...]
    cashflows: tuple[ExposureCCSCashflowRow, ...]
    path_values: ExposureCCSPathValues | None = None
    additional_results_precision: int = 12
    scenario_limitation: str = _SCENARIO_LIMITATION

    def __post_init__(self) -> None:
        source = tuple(tuple(item) for item in self.source_sha256)
        results, cashflows = tuple(self.additional_results), tuple(self.cashflows)
        if not isinstance(self.diagnostic, ExposureCCSDiagnostic):
            raise ExposureCCSReportError("CCS reports require computed ExposureCCSDiagnostic values")
        if not source or any(len(item) != 2 or not item[0] or not item[1] for item in source):
            raise ExposureCCSReportError("CCS reports must retain source hashes")
        if not results or not cashflows:
            raise ExposureCCSReportError("CCS report populations must contain computed rows")
        if self.additional_results_precision != 12:
            raise ExposureCCSReportError("original Exposure CCS additional-results precision must be 12")
        ids = {trade_id for trade_id in self.diagnostic.npv_eur}
        if ({item.trade_id for item in results} != ids
                or {item.trade_id for item in cashflows} != ids):
            raise ExposureCCSReportError("CCS report trade membership differs from computed valuation")
        if self.path_values is not None:
            if not isinstance(self.path_values, ExposureCCSPathValues):
                raise ExposureCCSReportError("path marks must use the integrated ExposureCCSPathValues type")
            path_source = dict(self.path_values.source_sha256)
            if (self.path_values.scope != "source_ccs_gaussian_path_exposure_no_native_xva_acceptance"
                    or self.path_values.dates[0] != date(2016, 2, 5)
                    or set(self.path_values.marks_eur) != ids
                    or path_source.get("portfolio_ccs.xml") != dict(source).get("portfolio_ccs.xml")
                    or path_source.get("fx_conventions.xml") != dict(source).get("conventionsFile")):
                raise ExposureCCSReportError("path marks do not match the original CCS source identity")
        object.__setattr__(self, "source_sha256", source)
        object.__setattr__(self, "additional_results", results)
        object.__setattr__(self, "cashflows", cashflows)


def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _source_analytics(root: ET.Element) -> None:
    def parameters(kind: str) -> dict[str, str]:
        nodes = root.findall(f"./Analytics/Analytic[@type='{kind}']")
        if len(nodes) != 1:
            raise ExposureCCSReportError(f"raw ore_ccs.xml must select one {kind} analytic")
        values: dict[str, str] = {}
        for node in nodes[0].findall("./Parameter"):
            name = node.get("name")
            if not name or name in values:
                raise ExposureCCSReportError(f"duplicate or unnamed {kind} report parameter")
            values[name] = (node.text or "").strip()
        return values

    npv = parameters("npv")
    cashflow = parameters("cashflow")
    if (npv.get("active") != "Y" or npv.get("additionalResults") != "Y"
            or npv.get("additionalResultsReportPrecision") != "12"
            or cashflow.get("active") != "Y"):
        raise ExposureCCSReportError("raw CCS request must enable NPV additionalResults and cashflow reports")
    if (npv.get("baseCurrency") != "EUR" or npv.get("outputFileName") != "npv.csv"
            or cashflow.get("outputFileName") != "flows.csv"):
        raise ExposureCCSReportError("raw CCS report request differs from the pinned output contract")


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
    source_trades = root.findall("./Trade")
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
    if coupon.reset_notional is None or flow.source_fx_usd_per_eur is None:
        raise ExposureCCSReportError(f"missing computed FX reset notional for {flow.flow_id}")
    value = coupon.reset_notional.amount(flow.source_fx_usd_per_eur)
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
    if flow.source_fx_usd_per_eur is None or flow.source_fx_usd_per_eur <= 0:
        raise ExposureCCSReportError(f"missing positive reset FX value for {flow.flow_id}")
    # ORE resolves the source USD-per-EUR quote to FX-ECB-USD-EUR (EUR per USD).
    return event.reset_notional.fixing_date, 1.0 / flow.source_fx_usd_per_eur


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
    put("isdaBaseProduct", "string", "Cross Currency")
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
            put(f"index[{label}]", "string", coupon.index)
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


def _cashflow_rows(
    contract: CCSContract,
    contract_flows: tuple[CCSValuedFlow, ...],
    day_counters: Mapping[tuple[str, int], ql.DayCounter],
    asof: date,
) -> tuple[ExposureCCSCashflowRow, ...]:
    by_id = {flow.flow_id: flow for flow in contract_flows}
    rows: list[ExposureCCSCashflowRow] = []
    principal_numbers: dict[int, int] = {0: 0, 1: 0}

    for coupon in contract.coupons:
        flow = by_id.get(f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon")
        if flow is None:
            if coupon.payment_date > asof:
                raise ExposureCCSReportError(f"missing unpaid coupon flow {contract.trade_id}:{coupon.leg_no}:{coupon.number}")
            continue
        if flow.rate is None:
            raise ExposureCCSReportError(f"computed coupon has no rate: {flow.flow_id}")
        notional = _coupon_notional(coupon, flow)
        projected = coupon.index is not None and coupon.fixing_date is not None and coupon.fixing_date > asof
        rows.append(ExposureCCSCashflowRow(
            contract.trade_id, coupon.number, coupon.leg_no, flow.payment_date,
            "InterestProjected" if projected else "Interest", flow.signed_amount_local,
            flow.currency, flow.rate, coupon.accrual, coupon.accrual_start, coupon.accrual_end,
            _accrued_amount(coupon, day_counters[(contract.trade_id, coupon.leg_no)],
                            notional, flow.rate, asof),
            coupon.fixing_date,
            flow.rate - coupon.spread if coupon.index is not None else None,
            notional, flow.discount_factor, flow.signed_amount_local * flow.discount_factor,
            flow.fx_local_to_eur, flow.present_value_eur,
        ))

    for event in contract.principal_events:
        principal_numbers[event.leg_no] += 1
        flow = by_id.get(event.event_id)
        if flow is None:
            if event.payment_date > asof:
                raise ExposureCCSReportError(f"missing unpaid principal flow {event.event_id}")
            continue
        fixing_date, fixing_value = _principal_fixing(event, flow)
        rows.append(ExposureCCSCashflowRow(
            contract.trade_id, principal_numbers[event.leg_no], event.leg_no + 2,
            flow.payment_date, "Notional", flow.signed_amount_local, flow.currency,
            None, None, None, None, None, fixing_date, fixing_value, None,
            flow.discount_factor, flow.signed_amount_local * flow.discount_factor,
            flow.fx_local_to_eur, flow.present_value_eur,
        ))

    # The native report loops the portfolio's ordered trade map, then leg and cashflow.
    rows.sort(key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no))
    observed = {(row.trade_id, row.leg_no, row.cashflow_no) for row in rows}
    if len(observed) != len(rows):
        raise ExposureCCSReportError(f"duplicate native cashflow identity for {contract.trade_id}")
    return tuple(rows)


def build_original_exposure_ccs_reports(
    ore_xml: Path, *, path_values: ExposureCCSPathValues | None = None,
) -> ExposureCCSReportPopulation:
    """Compute reports and optionally retain already-computed CCS path marks."""
    # Compute raw values before looking at any historical report output.
    try:
        diagnostic = price_original_exposure_ccs(Path(ore_xml))
    except Exception as exc:
        raise ExposureCCSReportError(f"source CCS valuation failed: {exc}") from exc

    entrypoint = Path(ore_xml).resolve()
    try:
        root = ET.fromstring(entrypoint.read_bytes())
        _source_analytics(root)
        asof = _source_asof(root)
        portfolio_xml = (entrypoint.parent / "portfolio_ccs.xml").read_bytes()
        conventions_xml = (entrypoint.parent / "../../Input/conventions.xml").resolve().read_bytes()
        book = compile_exposure_ccs(portfolio_xml, conventions_xml)
    except (OSError, ET.ParseError, UnsupportedCCSContract) as exc:
        raise ExposureCCSReportError(f"cannot bind reports to original CCS source: {exc}") from exc

    hashes = dict(diagnostic.source_sha256)
    if (hashes.get("oreXml") is None
            or hashes.get("portfolio_ccs.xml") != book.source_sha256
            or hashes.get("conventionsFile") != book.fx_convention_sha256):
        raise ExposureCCSReportError("computed CCS values and raw report sources do not share the same hashes")
    day_counters = _source_day_counters(portfolio_xml, book)
    flow_by_trade: dict[str, list[CCSValuedFlow]] = {c.trade_id: [] for c in book.contracts}
    for flow in diagnostic.flows:
        if flow.trade_id not in flow_by_trade:
            raise ExposureCCSReportError(f"computed flow has unknown trade ID {flow.trade_id}")
        flow_by_trade[flow.trade_id].append(flow)

    results = tuple(_additional_results(contract, tuple(flow_by_trade[contract.trade_id]), asof)
                    for contract in book.contracts)
    cashflows = tuple(row for contract in book.contracts
                      for row in _cashflow_rows(contract, tuple(flow_by_trade[contract.trade_id]),
                                                day_counters, asof))
    if len(cashflows) != len(diagnostic.flows):
        raise ExposureCCSReportError("not every computed unpaid coupon or principal has a report row")
    return ExposureCCSReportPopulation(
        diagnostic, tuple(sorted(hashes.items())), results, cashflows, path_values,
    )


def render_original_exposure_ccs_reports(
    population: ExposureCCSReportPopulation,
) -> Mapping[str, str]:
    """Serialize a computed population without reading or copying report files."""
    if not isinstance(population, ExposureCCSReportPopulation):
        raise ExposureCCSReportError("typed source-bound CCS report population required")
    rows = []
    for value in population.cashflows:
        def number(item: float | None, places: int) -> str:
            return NA if item is None else format(item, f".{places}f")

        rows.append({
            "#TradeId": value.trade_id,
            "Type": "Swap",
            "CashflowNo": value.cashflow_no,
            "LegNo": value.leg_no,
            "PayDate": value.payment_date.isoformat(),
            "FlowType": value.flow_type,
            "Amount": number(value.amount, 4),
            "Currency": value.currency,
            "Coupon": number(value.coupon, 10),
            "Accrual": number(value.accrual, 10),
            "AccrualStartDate": value.accrual_start.isoformat() if value.accrual_start else NA,
            "AccrualEndDate": value.accrual_end.isoformat() if value.accrual_end else NA,
            "AccruedAmount": number(value.accrued_amount, 4),
            "fixingDate": value.fixing_date.isoformat() if value.fixing_date else NA,
            "fixingValue": number(value.fixing_value, 10),
            "Notional": number(value.notional, 4),
            "DiscountFactor": number(value.discount_factor, 10),
            "PresentValue": number(value.present_value, 10),
            "FXRate(Local-Base)": number(value.fx_local_to_eur, 10),
            "PresentValue(Base)": number(value.present_value_eur, 10),
            "BaseCurrency": value.base_currency,
            "FloorStrike": NA,
            "CapStrike": NA,
            "FloorVolatility": NA,
            "CapVolatility": NA,
            "EffectiveFloorVolatility": NA,
            "EffectiveCapVolatility": NA,
        })
    return {
        "additional_results.csv": render_native_additional_results(
            population.additional_results, precision=population.additional_results_precision,
        ),
        "flows.csv": _csv(FLOW_COLUMNS, rows),
    }
