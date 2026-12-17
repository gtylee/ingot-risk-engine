"""Ordinary midpoint CDS report rows on the selected pricing market."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import fsum
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _build_curve_closure
from ingot.adapters.ore_input import read_request
from ingot.adapters.report_inputs.market_risk_credit_option_ordinary import ordinary_black_index_option
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.risk_inputs.ore_credit_risk_source import (
    CreditRiskSource, _required, _source_contract, build_source_hazard,
)
from ingot.errors import UnsupportedInputError
from ingot.products.cds import price_midpoint_cds_with_premiums
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow


@dataclass(frozen=True, slots=True)
class OrdinaryCreditRows:
    npv_rows: tuple[OreNpvReportRow, ...]
    cashflow_rows: tuple[OreCashflowReportRow, ...]
    blocked: dict[str, str]


def price_market_risk_ordinary_credit(
    ore_xml: str | Path, *, trade_ids: tuple[str, ...],
) -> OrdinaryCreditRows:
    """Get ordinary NPV and paid-premium rows without constructing a sensitivity market."""
    entrypoint = Path(ore_xml).resolve()
    root = ET.parse(entrypoint).getroot()
    request = read_request(entrypoint, analytic_scope=frozenset({"npv"}), trade_ids=(),
                           allow_empty_portfolio=True, allow_external_pricing_engines=True)
    paths = {**request.source_files, "entrypoint": entrypoint}
    receipt = tuple(sorted((key, sha256(path.read_bytes()).hexdigest()) for key, path in paths.items()))
    roles = resolve_market_roles(root, paths["marketConfigFile"])
    role = roles["pricing"]
    asof, base = request.context.asof, request.context.base_currency
    src = CreditRiskSource(asof, base, paths, role, (), {}, receipt)
    trades = ET.parse(paths["portfolioFile"]).getroot().findall("./Trade")
    if (not trade_ids or len(set(trade_ids)) != len(trade_ids)
            or len(set(node.get("id") for node in trades)) != len(trades)):
        raise UnsupportedInputError("ordinary credit partition requires unique source trade ids")
    selected = {node.get("id"): node for node in trades if node.get("id") in trade_ids}
    if selected.keys() != set(trade_ids):
        raise UnsupportedInputError("ordinary credit partition does not match source trades")
    engines = ET.parse(paths["pricingEnginesFile"]).getroot()
    reference = role.objects["DiscountingCurves"].values.get(base)
    if not reference:
        raise UnsupportedInputError("missing pricing-role discount curve for ordinary credit")
    curves, failures, _, _ = _build_curve_closure((reference,), paths, asof, {}, {})
    if failures or reference not in curves:
        raise UnsupportedInputError(f"ordinary credit discount source unavailable: {failures}")
    discount = curves[reference]
    q_asof = ql.Date.from_date(asof)
    credits = {}
    npvs, cashflows, blocked = [], [], {}
    for trade_id, trade in sorted(selected.items()):
        try:
            kind = _required(trade, "TradeType")
            if kind == "IndexCreditDefaultSwapOption":
                terms, pv, premiums = ordinary_black_index_option(
                    src, trade, engines, roles, discount, reference, credits)
            else:
                if kind not in ("CreditDefaultSwap", "IndexCreditDefaultSwap"):
                    raise UnsupportedInputError("no ordinary midpoint CDS implementation for this product")
                candidates = engines.findall(f"./Product[@type='{kind}']")
                if len(candidates) != 1 or candidates[0].findall("ModelParameters/*"):
                    raise UnsupportedInputError("ordinary source CDS engine not unique or has unsupported parameters")
                terms, _ = _source_contract(trade, candidates[0])
                if terms.currency != base:
                    raise UnsupportedInputError("ordinary credit currently requires reporting-currency premiums")
                for name, _ in terms.components:
                    if name not in credits:
                        credits[name] = build_source_hazard(src, name)
                pv, premiums = price_midpoint_cds_with_premiums(
                    terms, asof=asof, discount=discount, credit={n: credits[n] for n, _ in terms.components})
            if not premiums:
                raise UnsupportedInputError("ordinary credit requires a future premium schedule")
            notional = fsum(n for _, n in terms.components)
            maturity = premiums[-1].payment_date
            npv = OreNpvReportRow(trade_id, kind, maturity, _maturity_time(asof, maturity), pv,
                                  base, pv, base, notional, base, notional,
                                  _required(trade, "Envelope/NettingSetId"),
                                  _required(trade, "Envelope/CounterParty"))
            flows = []
            for i, flow in enumerate(premiums, 1):
                pay = ql.Date.from_date(flow.payment_date)
                df = discount.discount(pay) if pay > q_asof else 0.0
                pv_flow = flow.amount * df
                flows.append(OreCashflowReportRow(
                    trade_id, kind, i, 0, flow.payment_date, "Interest", flow.amount, base,
                    terms.running_rate, flow.accrual, flow.accrual_start, flow.accrual_end,
                    flow.accrued, None, None, notional, df, pv_flow, 1.0, pv_flow, base))
            npvs.append(npv)
            cashflows.extend(flows)
        except (UnsupportedInputError, ValueError, RuntimeError, KeyError) as exc:
            blocked[trade_id] = str(exc)
    src.assert_unchanged()
    return OrdinaryCreditRows(tuple(npvs), tuple(cashflows), blocked)
