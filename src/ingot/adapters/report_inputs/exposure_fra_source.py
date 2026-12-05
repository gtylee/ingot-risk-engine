"""Source-bound deterministic ORE reports for the original Exposure FRA case.

This adapter renders only the active NPV and cashflow reports from the
independently built raw-input pricing ledger.  It also returns explicit status
for every active analytic in ``ore_fra.xml``; incomplete curves, simulation,
and XVA requests are reported as unsupported instead of being hidden or
replaced with partial output.
"""
from __future__ import annotations
import csv
import io
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET
import QuantLib as ql
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import (
    ExposureFraCashflow,
    ExposureFraPricingDiagnostic,
    price_original_exposure_fra,
)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, NA, _csv, _maturity_time
from ingot.adapters.report_inputs.original_curves import inspect_original_curves_report
from ingot.adapters.report_inputs.exposure_fra_types import ExposureFraReportError

def _active_analytics(root: ET.Element) -> dict[str, ET.Element]:
    found: dict[str, ET.Element] = {}
    for analytic in root.findall("./Analytics/Analytic"):
        name = analytic.get("type")
        if not name or name in found:
            raise ExposureFraReportError("original FRA analytics contain a missing or duplicate type")
        found[name] = analytic
    return found

def _parameter(analytic: ET.Element, name: str, default: str | None = None) -> str | None:
    values = analytic.findall(f"./Parameter[@name='{name}']")
    if len(values) > 1:
        raise ExposureFraReportError(f"duplicate {analytic.get('type')} parameter {name}")
    return (values[0].text or "").strip() if values else default

def _relative_output(analytic: ET.Element, default: str) -> str:
    value = _parameter(analytic, "outputFileName", default)
    assert value is not None
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not value:
        raise ExposureFraReportError(f"unsafe {analytic.get('type')} output file name")
    return value

def _active(analytic: ET.Element) -> bool:
    flag = _parameter(analytic, "active")
    if flag not in {"Y", "N"}:
        raise ExposureFraReportError(f"{analytic.get('type')} analytic has no valid active flag")
    return flag == "Y"

def _date(value: str) -> date:
    return date.fromisoformat(value) if "-" in value else date(int(value[:4]), int(value[4:6]), int(value[6:8]))

def _finite(value: float, label: str) -> float:
    value = float(value)
    if not isfinite(value):
        raise ExposureFraReportError(f"non-finite {label} in FRA report")
    return value

def _fixed(value: float, places: int, label: str) -> str:
    return format(_finite(value, label), f".{places}f")

def _raw_metadata(root: ET.Element, source: ExposureFraPricingDiagnostic):
    trades = root.findall("./Portfolio/Trade")
    if not trades:
        # The portfolio is in the sibling file named by the pinned setup.
        portfolio_name = root.findtext("./Setup/Parameter[@name='portfolioFile']")
        if portfolio_name != "portfolio_fra.xml":
            raise ExposureFraReportError("original FRA portfolio selector changed")
        portfolio_root = ET.fromstring((source.market.entrypoint.parent / portfolio_name).read_bytes())
        trades = portfolio_root.findall("./Trade")
    metadata: dict[str, dict[str, object]] = {}
    for trade in trades:
        trade_id = trade.get("id")
        trade_type = (trade.findtext("TradeType") or "").strip()
        envelope = trade.find("Envelope")
        if not trade_id or envelope is None or trade_id in metadata:
            raise ExposureFraReportError("original FRA trade identity or envelope is missing")
        cp = (envelope.findtext("CounterParty") or "").strip()
        netting = (envelope.findtext("NettingSetId") or cp).strip()
        if not cp or not netting:
            raise ExposureFraReportError(f"{trade_id} counterparty or netting set is missing")

        if trade_type == "ForwardRateAgreement":
            data = trade.find("ForwardRateAgreementData")
            if data is None:
                raise ExposureFraReportError(f"{trade_id} FRA data is missing")
            currency = (data.findtext("Currency") or "").strip()
            notional = float((data.findtext("Notional") or "nan").strip())
            maturity = _date((data.findtext("EndDate") or "").strip())
            leg_count = 1
            leg_kind = ("fra",)
            leg_rates = (float((data.findtext("Strike") or "nan").strip()),)
            leg_spreads = (0.0,)
        elif trade_type == "Swap":
            leg_data = trade.findall("./SwapData/LegData")
            if not leg_data:
                raise ExposureFraReportError(f"{trade_id} swap legs are missing")
            currencies = {(leg.findtext("Currency") or "").strip() for leg in leg_data}
            notionals = {float((leg.findtext("./Notionals/Notional") or "nan").strip()) for leg in leg_data}
            if len(currencies) != 1 or len(notionals) != 1:
                raise ExposureFraReportError(f"{trade_id} has unsupported multi-currency or changing notionals")
            currency = next(iter(currencies))
            notional = next(iter(notionals))
            leg_count = len(leg_data)
            leg_kind_values: list[str] = []
            rate_values: list[float] = []
            spread_values: list[float] = []
            for leg in leg_data:
                kind = (leg.findtext("LegType") or "").strip()
                leg_kind_values.append(kind)
                if kind == "Fixed":
                    rate_values.append(float((leg.findtext("./FixedLegData/Rates/Rate") or "nan").strip()))
                    spread_values.append(0.0)
                elif kind == "Floating":
                    rate_values.append(float("nan"))
                    spread_values.append(float((leg.findtext("./FloatingLegData/Spreads/Spread") or "nan").strip()))
                else:
                    raise ExposureFraReportError(f"{trade_id} has unsupported leg type {kind!r}")
            leg_kind, leg_rates, leg_spreads = tuple(leg_kind_values), tuple(rate_values), tuple(spread_values)
            # ORE Swap::build sets maturity to the last adjusted payment date.
            dated = [row.payment_date for row in source.cashflows if row.trade_id == trade_id]
            if not dated:
                raise ExposureFraReportError(f"{trade_id} has no calculated future payments")
            maturity = max(dated)
        else:
            raise ExposureFraReportError(f"unsupported original trade type {trade_type!r}")
        metadata[trade_id] = {
            "trade_type": trade_type, "currency": currency, "notional": notional,
            "maturity": maturity, "counterparty": cp, "netting_set": netting,
            "leg_count": leg_count, "leg_kind": leg_kind,
            "leg_rates": leg_rates, "leg_spreads": leg_spreads,
        }
    if set(metadata) != set(source.npv_eur):
        raise ExposureFraReportError("raw portfolio trades differ from the priced source ledger")
    return metadata
