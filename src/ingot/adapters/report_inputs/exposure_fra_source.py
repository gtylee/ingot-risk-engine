"""Source-bound deterministic ORE reports for the original Exposure FRA case.

This adapter renders only the active NPV and cashflow reports from the
independently built raw-input pricing ledger.  It also returns explicit status
for every active analytic in ``ore_fra.xml``; incomplete curves, simulation,
and XVA requests are reported as unsupported instead of being hidden or
replaced with partial output.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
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
from ingot.adapters.report_inputs.exposure_fra_types import ExposureFraReportError

def _date(value: str) -> date:
    return date.fromisoformat(value) if "-" in value else date(int(value[:4]), int(value[4:6]), int(value[6:8]))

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
            leg_indices, fixing_lags = (None,), (None,)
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
            index_values = []
            lag_values = []
            for leg in leg_data:
                kind = (leg.findtext("LegType") or "").strip()
                leg_kind_values.append(kind)
                if kind == "Fixed":
                    rate_values.append(float((leg.findtext("./FixedLegData/Rates/Rate") or "nan").strip()))
                    spread_values.append(0.0)
                    index_values.append(None)
                    lag_values.append(None)
                elif kind == "Floating":
                    rate_values.append(float("nan"))
                    spread_values.append(float((leg.findtext("./FloatingLegData/Spreads/Spread") or "nan").strip()))
                    index_values.append((leg.findtext("./FloatingLegData/Index") or "").strip())
                    lag_values.append(int(leg.findtext("./FloatingLegData/FixingDays")))
                else:
                    raise ExposureFraReportError(f"{trade_id} has unsupported leg type {kind!r}")
            leg_kind, leg_rates, leg_spreads = tuple(leg_kind_values), tuple(rate_values), tuple(spread_values)
            leg_indices, fixing_lags = tuple(index_values), tuple(lag_values)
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
            "leg_indices": leg_indices, "fixing_lags": fixing_lags,
        }
    if set(metadata) != set(source.npv_eur):
        raise ExposureFraReportError("raw portfolio trades differ from the priced source ledger")
    return metadata
