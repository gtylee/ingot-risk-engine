"""Today-market equity report rows for a source-selected exposure partition."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real

from ingot.adapters.report_inputs.equity_linear_cli import _cashflow_row, _npv_row, _price
from ingot.adapters.report_inputs.equity_linear_market import EquityLinearMarket
from ingot.adapters.report_inputs.equity_linear_source import EquityLinearSource
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_npv import OreNpvReportRow


@dataclass(frozen=True, slots=True)
class EquityOrdinaryReports:
    """Typed rows; native equity forwards have NPV but no cashflow report rows."""

    npv: tuple[OreNpvReportRow, ...]
    cashflows: tuple[OreCashflowReportRow, ...]


def _is_currency(value: object) -> bool:
    return (type(value) is str and len(value) == 3 and value.isascii()
            and value.isalpha() and value.isupper())


def _conversion(base_currency: str, local_currency: str, fx_to_base: Mapping[str, float]) -> float:
    if not _is_currency(base_currency) or not _is_currency(local_currency):
        raise UnsupportedInputError("equity ordinary reporting requires explicit currency codes")
    if not isinstance(fx_to_base, Mapping):
        raise TypeError("equity ordinary reporting requires an explicit local-to-base FX mapping")
    rates = dict(fx_to_base)
    # There is no inverse-rate lookup, implicit cross, or simulation-path
    # conversion here. The pricing source supplies units of base per local.
    if any(not _is_currency(currency) or isinstance(value, bool) or not isinstance(value, Real)
           or not isfinite(float(value)) or value <= 0.0 for currency, value in rates.items()):
        raise UnsupportedInputError("equity ordinary FX rates must be finite positive local-to-base units")
    if base_currency in rates and rates[base_currency] != 1.0:
        raise UnsupportedInputError("equity ordinary reporting currency conversion must be one")
    if local_currency == base_currency:
        return 1.0
    if local_currency not in rates:
        raise UnsupportedInputError(
            f"equity ordinary pricing requires explicit {local_currency} to {base_currency} FX conversion")
    return float(rates[local_currency])


def price_exposure_equity_ordinary(
    market: EquityLinearMarket, *, base_currency: str, fx_to_base: Mapping[str, float],
) -> EquityOrdinaryReports:
    """Reuse the selected equity pricing market; convert local values exactly once.

    The supplied market has distinct resolved payment, forecast and dividend
    roles and fixed ATM lognormal volatility. The FX mapping comes from the
    same ordinary pricing snapshot, not a scenario model. Premiums are valued
    and signed in the option's own currency before FX conversion. Report rows
    retain the native expected-payoff/premium row IDs (both flow 1, leg 0).
    """
    if type(market) is not EquityLinearMarket or type(market.source) is not EquityLinearSource:
        raise TypeError("source-resolved EquityLinearMarket is required")
    source = market.source
    source.require_current()
    currency = source.currency
    fx = _conversion(base_currency, currency, fx_to_base)
    if (not source.trades or len({trade.contract.trade_id for trade in source.trades}) != len(source.trades)
            or any((trade.contract.currency, trade.contract.underlying_id) != (currency, source.name)
                   for trade in source.trades)):
        raise UnsupportedInputError("equity ordinary trades do not bind the selected currency and underlying")
    if (market.pay_curve.curve_id == market.forecast_curve.curve_id
            or any(curve.provenance != source.provenance for curve in
                   (market.pay_curve, market.forecast_curve, market.dividend_curve))):
        raise UnsupportedInputError("equity ordinary pricing requires source-bound independent curve roles")

    spot = market.spot_at(market.spot)
    npv, cashflows = [], []
    for trade in source.trades:
        value = _price(trade, market, spot=spot, payment=market.pay_curve,
                       forecast=market.forecast_curve, dividend=market.dividend_curve, vol=market.vol)
        row = _npv_row(trade, value, source.asof, currency)
        npv.append(replace(row, base_currency=base_currency, npv_base=row.npv_local * fx,
                           notional_base=row.notional * fx))
        for flow in value.flows:
            row = _cashflow_row(trade, flow, currency)
            cashflows.append(replace(row, base_currency=base_currency, fx_rate_local_to_base=fx,
                                     present_value_base=row.present_value * fx))

    source.require_current()
    return EquityOrdinaryReports(tuple(npv), tuple(cashflows))
