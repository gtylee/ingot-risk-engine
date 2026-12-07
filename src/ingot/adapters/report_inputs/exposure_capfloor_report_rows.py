"""Map the raw CapFloor valuation ledger into the shared ORE row schemas."""
from __future__ import annotations

from datetime import date

import QuantLib as ql

from ingot.adapters.product_inputs.raw_capfloor import (
    RawUsdCapFloorCase, RawUsdCapFloorTrade,
)
from ingot.adapters.product_inputs.raw_capfloor_pricing import RawCapFloorPricingDiagnostic
from ingot.reports.ore_cashflow import (
    OreCashflowNumberFormat, OreCashflowReportRow, render_ore_cashflow_report,
)
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import (
    OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report,
)
from ingot.adapters.ore_exposure_market_types import ExposureRoleMarket


def _base_fx(trade: RawUsdCapFloorTrade, base_currency: str,
             selected_role: ExposureRoleMarket) -> float:
    """Convert through the selected role's explicit source spot bindings."""
    return (selected_role.local_to_eur(trade.currency)
            / selected_role.local_to_eur(base_currency))


def capfloor_npv_report(
    case: RawUsdCapFloorCase, pricing: RawCapFloorPricingDiagnostic, base_currency: str,
    selected_role: ExposureRoleMarket,
) -> str:
    """Render ordinary priced trade rows without reading simulation T0 values."""
    priced = {item.trade_id: item for item in pricing.trades}
    if set(priced) != {trade.trade_id for trade in case.trades}:
        raise ValueError("cap/floor pricing does not cover the raw portfolio")
    rows = []
    for trade in sorted(case.trades, key=lambda item: item.trade_id):
        value = priced[trade.trade_id]
        fx = _base_fx(trade, base_currency, selected_role)
        rows.append(OreNpvReportRow(
            trade_id=trade.trade_id, trade_type="CapFloor", maturity=trade.end,
            maturity_time=_maturity_time(case.asof, trade.end),
            npv_local=value.usd_npv, npv_currency=trade.currency,
            npv_base=value.usd_npv * fx, base_currency=base_currency,
            notional=trade.notional, notional_currency=trade.currency,
            notional_base=trade.notional * fx,
            netting_set=trade.netting_set, counterparty=trade.counterparty,
        ))
    return render_ore_npv_report(rows, number_format=OreNpvNumberFormat.SOURCE_FIXED)


def capfloor_cashflow_rows(
    case: RawUsdCapFloorCase, pricing: RawCapFloorPricingDiagnostic, base_currency: str,
    selected_role: ExposureRoleMarket,
) -> tuple[OreCashflowReportRow, ...]:
    """Build source flow rows from the already-priced optionlet components."""
    source_trades = {trade.trade_id: trade for trade in case.trades}
    if len(source_trades) != len(case.trades):
        raise ValueError("cap/floor cashflow report requires unique source trade IDs")
    result = []
    ql_asof = ql.Date.from_date(case.asof)
    for priced in sorted(pricing.trades, key=lambda item: item.trade_id):
        trade = source_trades.get(priced.trade_id)
        if trade is None:
            raise ValueError("cap/floor pricing contains a trade absent from the raw portfolio")
        groups: dict[int, list] = {}
        for row in priced.rows:
            groups.setdefault(row.period, []).append(row)
        expected_rows = int(trade.cap_strike is not None) + int(trade.floor_strike is not None)
        trade_flows = []
        fx = _base_fx(trade, base_currency, selected_role)
        signed_notional = trade.position * trade.notional
        for period, items in sorted(groups.items()):
            if len(items) != expected_rows:
                raise ValueError(f"optionlet rows do not cover {trade.trade_id}/{period}")
            cap = [row for row in items if trade.cap_strike is not None
                   and row.strike == trade.cap_strike]
            floor = [row for row in items if trade.floor_strike is not None
                     and row.strike == trade.floor_strike]
            if (len(cap) != int(trade.cap_strike is not None)
                    or len(floor) != int(trade.floor_strike is not None)):
                raise ValueError(f"source strikes do not identify {trade.trade_id}/{period}")
            cap_row = cap[0] if cap else None
            floor_row = floor[0] if floor else None
            reference = cap_row or floor_row
            assert reference is not None
            coupon = ((floor_row.unit_option_value - cap_row.unit_option_value)
                      if cap_row is not None and floor_row is not None
                      else cap_row.unit_option_value if cap_row is not None
                      else floor_row.unit_option_value)
            amount = signed_notional * coupon * reference.accrual_fraction
            discount_factor = reference.usd_in_eur_df
            present_value = amount * discount_factor
            accrued = 0.0
            if reference.accrual_start < case.asof < reference.accrual_end:
                ql_start = ql.Date.from_date(reference.accrual_start)
                elapsed = trade.day_count.yearFraction(ql_start, ql_asof)
                accrued = signed_notional * coupon * elapsed
            trade_flows.append(OreCashflowReportRow(
                trade_id=trade.trade_id, trade_type="CapFloor",
                cashflow_no=period, leg_no=0,
                payment_date=reference.payment_date,
                flow_type=("InterestProjected" if reference.fixing_date > case.asof
                           else "Interest"),
                amount=amount, currency=trade.currency, coupon=coupon,
                accrual=reference.accrual_fraction,
                accrual_start=reference.accrual_start,
                accrual_end=reference.accrual_end, accrued_amount=accrued,
                fixing_date=reference.fixing_date, fixing_value=reference.index_rate,
                notional=signed_notional, discount_factor=discount_factor,
                present_value=present_value, fx_rate_local_to_base=fx,
                present_value_base=present_value * fx, base_currency=base_currency,
                floor_strike=trade.floor_strike, cap_strike=trade.cap_strike,
                floor_volatility=None if floor_row is None else floor_row.normal_vol,
                cap_volatility=None if cap_row is None else cap_row.normal_vol,
            ))
        flow_npv = sum(row.present_value for row in trade_flows)
        # ORE builds a collar as a payer Swap leg and applies the trade
        # multiplier to the instrument NPV, so its cashflows have the other sign.
        sign = -1.0 if trade.option_type == "collar" else 1.0
        if abs(flow_npv - sign * priced.usd_npv) > 1e-8:
            raise ValueError(f"cap/floor cashflow PV does not reconcile for {trade.trade_id}")
        result.extend(trade_flows)
    return tuple(result)


def render_capfloor_cashflows(rows: tuple[OreCashflowReportRow, ...]) -> str:
    return render_ore_cashflow_report(rows, number_format=OreCashflowNumberFormat.SOURCE_FIXED)


__all__ = ["capfloor_npv_report", "capfloor_cashflow_rows", "render_capfloor_cashflows"]
