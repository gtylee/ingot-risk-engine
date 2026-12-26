"""Independent ordinary product reports admitted on the source pricing role."""
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.exposure_ccs_ordinary_cli import price_ordinary_ccs_partition
from ingot.adapters.report_inputs.market_risk_capfloor_ordinary import price_market_risk_ordinary_capfloors
from ingot.adapters.report_inputs.market_risk_fx_option_ordinary import price_ordinary_fx_option_partition
from ingot.adapters.report_inputs.market_risk_credit_ordinary import price_market_risk_ordinary_credit
from ingot.adapters.report_inputs.market_risk_equity_ordinary import (
    price_market_risk_ordinary_equity_options,
)
from ingot.adapters.report_inputs.market_risk_ordinary_swaption import price_market_risk_ordinary_swaption
from ingot.adapters.report_inputs.market_risk_inflation_ordinary import (
    is_coupon_inflation_swap, price_market_risk_ordinary_inflation,
)
from ingot.adapters.report_inputs.market_risk_zero_coupon_cpi import (
    is_zero_coupon_cpi_swap, price_market_risk_ordinary_zero_coupon_cpi,
)
from ingot.adapters.report_inputs.market_risk_special_rates_ordinary import (
    ordinary_special_rate_family, price_market_risk_special_rates,
)
from ingot.adapters.report_inputs.market_risk_tranche_ordinary import price_ordinary_tranche_partition
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.errors import UnsupportedInputError
from ingot.sensitivity.types import UnsupportedSensitivityError


def _append_ordinary_partition(content, partition):
    """Append disjoint native report rows without reformatting their decimals."""
    if content is None:
        return partition
    existing_header = content.splitlines()[0]
    header, _, rows = partition.partition("\n")
    if header.rstrip("\r") != existing_header:
        raise UnsupportedInputError("ordinary partition report schemas differ")
    return content.rstrip("\r\n") + "\n" + rows


def ordinary_report_scope(source_trade_ids, selected_trade_ids, partition_rows, *, one_row_per_trade):
    """Validate disjoint ordinary partitions and determine coverage per output.

    A union may cover ordinary NPV without covering cashflows or all market
    data. Only explicitly emitted extra rows are claimed in this pilot.
    """
    base = set(selected_trade_ids)
    extra = {row.trade_id for row in partition_rows}
    source = set(source_trade_ids)
    computed = base | extra
    if base & extra or computed - source or (one_row_per_trade and len(partition_rows) != len(extra)):
        raise UnsupportedInputError("ordinary partitions do not cover disjoint source trades")
    return computed, bool(source and computed == source)


def price_ordinary_partitions(source, root, scope, audit, excluded):
    """Admit validated product partitions without reinterpreting unrelated trades."""
    extra_npvs, extra_cashflows = [], []
    capfloor_ids = tuple(trade_id for trade_id, kind in audit.portfolio_trade_types
                         if kind == "CapFloor" and trade_id in excluded)
    if capfloor_ids:
        try:
            rows = price_market_risk_ordinary_capfloors(source, trade_ids=capfloor_ids)
        except (UnsupportedInputError, UnsupportedSensitivityError) as exc:
            excluded.update((trade_id, f"ordinary cap/floor pricing: {exc}")
                            for trade_id in capfloor_ids)
        else:
            extra_npvs.extend(rows.npv_rows)
            extra_cashflows.extend(rows.cashflow_rows)
    for trade_id, kind in audit.portfolio_trade_types:
        if kind != "FxOption" or trade_id not in excluded:
            continue
        try:
            receipt = price_ordinary_fx_option_partition(source, trade_id)
        except (ValueError, RuntimeError) as exc:
            excluded[trade_id] = f"ordinary FX option pricing: {exc}"
        else:
            extra_npvs.extend(receipt.rows.npv)
            extra_cashflows.extend(receipt.rows.cashflows)
    for trade_id, kind in audit.portfolio_trade_types:
        if kind != "EquityOption" or trade_id not in excluded:
            continue
        try:
            rows = price_market_risk_ordinary_equity_options(source, trade_ids=(trade_id,))
        except UnsupportedInputError as exc:
            excluded[trade_id] = f"ordinary equity option pricing: {exc}"
        else:
            extra_npvs.extend(rows.npv)
            extra_cashflows.extend(rows.cashflows)
    credit_ids = tuple(trade_id for trade_id, kind in audit.portfolio_trade_types
                       if kind in {"CreditDefaultSwap", "IndexCreditDefaultSwap", "IndexCreditDefaultSwapOption"} and trade_id in excluded)
    if credit_ids:
        try:
            credit = price_market_risk_ordinary_credit(source, trade_ids=credit_ids)
        except UnsupportedInputError as exc:
            excluded.update((trade_id, f"ordinary credit pricing: {exc}") for trade_id in credit_ids)
        else:
            extra_npvs.extend(credit.npv_rows)
            extra_cashflows.extend(credit.cashflow_rows)
            excluded.update((trade_id, f"ordinary credit pricing: {reason}")
                            for trade_id, reason in credit.blocked.items())
    for trade_id, kind in audit.portfolio_trade_types:
        if kind != "SyntheticCDO" or trade_id not in excluded:
            continue
        try:
            rows = price_ordinary_tranche_partition(source, trade_id)
        except (ValueError, RuntimeError) as exc:
            excluded[trade_id] = f"ordinary index tranche pricing: {exc}"
        else:
            extra_npvs.extend(rows.npv)
            extra_cashflows.extend(rows.cashflows)
    for trade_id, kind in audit.portfolio_trade_types:
        if kind != "Swaption" or trade_id not in excluded:
            continue
        try:
            rows = price_market_risk_ordinary_swaption(source, trade_id=trade_id)
        except UnsupportedInputError as exc:
            excluded[trade_id] = f"ordinary swaption pricing: {exc}"
        else:
            extra_npvs.extend(rows.npv_rows)
            extra_cashflows.extend(rows.cashflow_rows)
    if any(
            kind == "Swap" and trade_id in excluded
            for trade_id, kind in audit.portfolio_trade_types):
        # Resolve against the same whole original source, not a temporary
        # portfolio or the simulation/sensitivity market.
        setup = _parameters(root.find("./Setup"), "Setup")
        source_portfolio = _safe_input_file(
            scope.request.input_dir, setup.get("portfolioFile", ""), "selected portfolio")
        swaps = tuple(node for node in ET.parse(source_portfolio).getroot().findall("./Trade")
                      if node.get("id") in excluded and node.findtext("TradeType") == "Swap")
        inflation_ids = tuple(node.get("id") for node in swaps
                              if is_coupon_inflation_swap(node) and not is_zero_coupon_cpi_swap(node))
        if inflation_ids:
            try:
                rows = price_market_risk_ordinary_inflation(source, trade_ids=inflation_ids)
            except (ValueError, OSError, ET.ParseError) as exc:
                excluded.update((trade_id, f"ordinary inflation pricing: {exc}")
                                for trade_id in inflation_ids)
            else:
                extra_npvs.extend(rows.npv)
                extra_cashflows.extend(rows.cashflows)
        zero_coupon_cpi_ids = tuple(
            node.get("id") for node in swaps
            if node.get("id") in excluded and is_zero_coupon_cpi_swap(node))
        if zero_coupon_cpi_ids:
            try:
                rows = price_market_risk_ordinary_zero_coupon_cpi(
                    source, trade_ids=zero_coupon_cpi_ids)
            except (ValueError, OSError, ET.ParseError) as exc:
                excluded.update((trade_id, f"ordinary zero-coupon CPI pricing: {exc}")
                                for trade_id in zero_coupon_cpi_ids)
            else:
                extra_npvs.extend(rows.npv)
                extra_cashflows.extend(rows.cashflows)
        special_ids = tuple(
            node.get("id") for node in swaps
            if (node.get("id") not in inflation_ids + zero_coupon_cpi_ids
                and ordinary_special_rate_family(node) is not None))
        if special_ids:
            try:
                special = price_market_risk_special_rates(source, trade_ids=special_ids)
            except UnsupportedInputError as exc:
                excluded.update((trade_id, f"ordinary special-rate pricing: {exc}")
                                for trade_id in special_ids)
            else:
                extra_npvs.extend(special.npv_rows)
                extra_cashflows.extend(special.cashflow_rows)
                excluded.update(special.excluded)
        for trade in swaps:
            trade_id = trade.get("id")
            if (trade_id in inflation_ids or trade_id in zero_coupon_cpi_ids or trade_id in special_ids
                    or len({(leg.findtext("Currency") or "").strip()
                            for leg in trade.findall("./SwapData/LegData")} - {""}) < 2):
                continue
            try:
                rows = price_ordinary_ccs_partition(source, (trade_id,))
            except ValueError as exc:
                excluded[trade_id] = f"ordinary CCS pricing: {exc}"
            else:
                extra_npvs.extend(rows.npv)
                extra_cashflows.extend(rows.cashflows)
    return extra_npvs, extra_cashflows
