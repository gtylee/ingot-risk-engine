"""Prepared exact P-scenario pricing for bounded native rates/FX portfolios.

Input coordinates are ABSOLUTE built continuously compounded zero-rate nodes
(decimal rates), oriented FX spots and positive flat normal optionlet vols. This is
deterministic same-as-of repricing under a caller's P-scenario distribution,
not Q-measure XVA simulation, a model-path approximation, or quote bootstrap.
Unsupported inputs require an independent exact callback; no silent fallback.
"""
from __future__ import annotations

from hashlib import sha256
from math import sqrt
from typing import Mapping, Sequence

import numpy as np

from ingot.cashflows.resolved_capfloor_npv import prepare_capfloor_npv
from ingot.cashflows.resolved_linear_npv import prepare_fx_forward_npv
from ingot.cashflows.resolved_swap_npv import prepare_swap_npv
from ingot.domain.analytics_request import (
    AnalyticsRequest, AnalyticsSelection, Portfolio, ValuationSettings,
)
from ingot.domain.context import ValuationContext
from ingot.domain.risk_objective import RiskAxis
from ingot.domain.trades import CapFloorTrade, FXForward, Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.array_storage import Float64Array
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import MarketConfiguration, MarketInputs
from ingot.market.optionlet_vol_quote import FlatOptionletVolQuote
from ingot.numerical.backend import NumericalBackend
from ingot.products.normal_option import bachelier_unit_value
from ingot.numerical.log_discount import LogDiscountPoint
from ingot.risk_factors.types import RiskFactorDefinition, RiskFactorKey
from ingot.market_risk._batched_exact_slabs import _PreparedSlabs, workspace_per_row
from ingot.market_risk._batched_exact_plan import BatchedExactPlan, _Flow, _FxTrade, _Optionlet, _PLAN_TOKEN
from ingot.market_risk._batched_exact_result import BatchedExactResult, _ids
from ingot.market_risk.empirical_tail import contains_masked_array



def _spot_inventory(spots, asof, reporting, needed):
    quotes: dict[str, FxSpotQuote] = {}
    for quote in spots:
        if (not isinstance(quote, FxSpotQuote) or quote.asof != asof
                or reporting not in {quote.base_currency, quote.quote_currency}):
            raise ValueError("explicit direct reporting-currency spot quotes required")
        foreign = next(c for c in (quote.base_currency, quote.quote_currency) if c != reporting)
        if foreign in quotes:
            raise ValueError("ambiguous duplicate or reverse reporting spot quote")
        quotes[foreign] = quote
    if set(quotes) != needed:
        raise ValueError("spot quotes must cover precisely the selected foreign currencies")
    return quotes


def prepare_batched_exact(
    portfolio: Portfolio, *,
    context: ValuationContext,
    market: MarketInputs,
    market_configuration: MarketConfiguration,
    spots: Sequence[FxSpotQuote] = (),
    settings: ValuationSettings = ValuationSettings(),
    optionlet_vols: Mapping[str, FlatOptionletVolQuote] | None = None,
) -> BatchedExactPlan:
    """Compile existing local IRS, deliverable FX and normal cap/floor plans.

    Reuse native local IRS geometry and direct reporting spot conversion.
    FX forwards require future contractual maturity and one reporting leg.
    Selected log-linear dated curves and historical fixings remain bound.
    Each cap/floor trade ID needs its explicit flat normal optionlet quote;
    this is not a cap-price stripping or volatility-surface rebuild.
    """
    for value, cls in ((portfolio, Portfolio), (context, ValuationContext),
                       (market, MarketInputs), (market_configuration, MarketConfiguration),
                       (settings, ValuationSettings)):
        if not isinstance(value, cls):
            raise TypeError("typed native portfolio, valuation context, market and settings required")
    if context.asof != market.asof:
        raise ValueError("portfolio valuation and market dates differ")
    reporting = context.base_currency
    groups: dict[str, list[Swap]] = {}
    fx_trades: list[FXForward] = []
    caps: list[CapFloorTrade] = []
    trade_currencies: list[str] = []
    for trade in portfolio.trades:
        if isinstance(trade, Swap):
            currencies = {leg.currency for leg in trade.legs}
            if len(currencies) != 1:
                raise UnsupportedAnalyticsError("batched exact supports local IRS, not CCS")
            currency = next(iter(currencies))
            groups.setdefault(currency, []).append(trade)
        elif isinstance(trade, FXForward):
            currencies = {trade.bought_currency, trade.sold_currency}
            if reporting not in currencies:
                raise UnsupportedAnalyticsError("batched exact FX forward requires a reporting-currency leg")
            currency = next(c for c in currencies if c != reporting)
            fx_trades.append(trade)
        elif isinstance(trade, CapFloorTrade):
            currency = trade.currency
            caps.append(trade)
        else:
            raise UnsupportedAnalyticsError(
                "batched exact supports local fixed/term-index IRS, deliverable FX and flat normal cap/floors only; "
                "use the independent exact callback for other products")
        trade_currencies.append(currency)
    if optionlet_vols is not None and not isinstance(optionlet_vols, Mapping):
        raise ValueError("explicit flat optionlet volatility quotes must be keyed by cap/floor trade ID")
    vol_by_trade = {} if optionlet_vols is None else dict(optionlet_vols)
    if (set(vol_by_trade) != {t.trade_id for t in caps}
            or any(not isinstance(q, FlatOptionletVolQuote) for q in vol_by_trade.values())):
        raise ValueError("explicit flat optionlet volatility quotes must cover exactly the cap/floor trade IDs")
    if any(q.model != "normal" for q in vol_by_trade.values()):
        raise UnsupportedAnalyticsError("batched cap/floor supports positive flat normal volatility only")
    if caps and (settings.today_fixing != "historical" or settings.include_settlement_date_flows):
        raise UnsupportedAnalyticsError("batched cap/floor requires historical-today fixing and excludes paid asof flows")
    if contains_masked_array(spots):
        raise ValueError("spot quotes must not contain masked arrays")
    spot_by_currency = _spot_inventory(
        tuple(spots), context.asof, reporting, set(trade_currencies) - {reporting})

    try:
        swaps = tuple(
            prepare_swap_npv(AnalyticsRequest(
                ValuationContext(context.asof, currency), Portfolio(tuple(groups[currency])),
                market, market_configuration, settings,
                analytics=AnalyticsSelection(pricing=True, cashflows=False),
            ))
            for currency in sorted(groups)
        )
        forwards = tuple(
            prepare_fx_forward_npv(
                trade, context, market, market_configuration,
                settlement_date=trade.maturity, spot=spot_by_currency[
                    trade.bought_currency if trade.bought_currency != reporting else trade.sold_currency],
            )
            for trade in fx_trades
        )
        option_plans = tuple(
            prepare_capfloor_npv(
                trade, ValuationContext(context.asof, trade.currency), market, market_configuration,
                quote=vol_by_trade[trade.trade_id], at_par=settings.use_at_par_coupons_trades,
            )
            for trade in caps
        )
    except UnsupportedAnalyticsError as exc:
        raise UnsupportedAnalyticsError(
            f"{exc}; use independent exact callback for unsupported source/quote risk") from exc

    # One authenticated coordinate per physical node, including role aliases.
    nodes: dict[RiskFactorKey, tuple[RiskFactorDefinition, float, float]] = {}
    sources: dict[str, str] = {}
    subplans = (*swaps, *forwards, *option_plans)
    for plan in subplans:
        for curve_id, digest in plan.selection.curve_sources:
            if curve_id in sources and sources[curve_id] != digest:
                raise ValueError("resolved plans disagree on one physical curve source")
            sources[curve_id] = digest
        for definition, time, rate in zip(
                plan.risk_axis.definitions[:len(plan.node_times)],
                plan.node_times, plan.zero_rates, strict=True):
            row = (definition, time, rate)
            if definition.key in nodes and nodes[definition.key] != row:
                raise ValueError("resolved plans disagree on one physical curve node")
            nodes[definition.key] = row
    rate_rows = tuple(nodes[key] for key in sorted(nodes, key=lambda k: k.sort_key))
    ordered_spots = tuple(sorted(spot_by_currency.values(), key=lambda q: q.definition.key.sort_key))
    vols = {}
    for plan in option_plans:
        quote = plan.quote
        if quote.definition.key in vols and vols[quote.definition.key] != quote:
            raise ValueError("conflicting flat optionlet source quote for one physical factor")
        vols[quote.definition.key] = quote
    ordered_vols = tuple(vols[key] for key in sorted(vols, key=lambda k: k.sort_key))
    axis = RiskAxis(tuple(row[0] for row in rate_rows) +
                    tuple(q.definition for q in (*ordered_spots, *ordered_vols)))
    base = (tuple(row[2] for row in rate_rows) + tuple(q.rate for q in ordered_spots)
            + tuple(q.volatility for q in ordered_vols))
    times = tuple(row[1] for row in rate_rows)
    axis_positions = {key: i for i, key in enumerate(axis.keys)}
    trade_ids = tuple(t.trade_id for t in portfolio.trades)
    trade_positions = {t: i for i, t in enumerate(trade_ids)}

    def point_mapper(plan):
        # Source physical positions are one-based (common asof zero node).
        remap = (0, *(axis_positions[definition.key] + 1
                      for definition in plan.risk_axis.definitions[:len(plan.node_times)]))
        def remapped(point):
            return LogDiscountPoint(remap[point.left], remap[point.right], point.weight)
        return remapped

    flows = []
    for plan in swaps:
        remap = point_mapper(plan)
        for cashflow in plan.cashflows:
            flows.append(_Flow(
                trade_positions[cashflow.trade_id],
                remap(cashflow.discount_point), remap(cashflow.forward_start),
                remap(cashflow.forward_end), cashflow.index_accrual,
                cashflow.known_signed_amount, cashflow.signed_nominal_accrual, cashflow.spread,
            ))
    fx = []
    for plan in forwards:
        remap = point_mapper(plan)
        trade = plan.trade
        fx.append(_FxTrade(
            trade_positions[trade.trade_id], remap(plan.bought_discount),
            remap(plan.sold_discount), trade.bought_amount, trade.sold_amount,
            trade.bought_currency != reporting,
        ))
    optionlets = []
    for plan in option_plans:
        remap = point_mapper(plan)
        trade = plan.trade
        vol_col = axis_positions[plan.quote.definition.key]
        scale = trade.position * trade.notional * abs(trade.gearing)
        for row in plan.optionlets:
            payoff = (None if row.observed_fixing is None else
                      bachelier_unit_value(row.observed_fixing, plan.effective_strike, 0., plan.call))
            optionlets.append(_Optionlet(
                trade_positions[trade.trade_id], remap(row.discount),
                remap(row.forward_start), remap(row.forward_end),
                row.index_accrual, sqrt(row.expiry_time), vol_col,
                plan.effective_strike, plan.call, payoff, scale*row.coupon_accrual,
            ))
    optionlets.sort(key=lambda row: row.trade)
    conversions = tuple(
        (-1, False) if currency == reporting else (
            axis_positions[spot_by_currency[currency].definition.key],
            spot_by_currency[currency].base_currency == reporting)
        for currency in trade_currencies
    )
    # Stable sort retains original coupon order within each original trade.
    flows.sort(key=lambda flow: flow.trade)
    receipts = (*tuple(plan.identity for plan in subplans),
                sha256(repr(ordered_spots).encode()).hexdigest())
    return BatchedExactPlan(context, trade_ids, axis, base, times, receipts,
                           tuple(flows), tuple(fx), conversions,
                           _optionlets=tuple(optionlets), _token=_PLAN_TOKEN)



def reprice_batched_exact(
    plan: BatchedExactPlan,
    scenario_ids: Sequence[str | int],
    factor_keys: Sequence[RiskFactorKey],
    factor_values,
    *,
    base_id: str | int,
    base_values: Sequence[float] | None = None,
    measure: str = "P",
    return_trade_npvs: bool = False,
    workspace_bytes: int = 32 * 1024**2,
    max_output_bytes: int = 64 * 1024**2,
    optionlet_backend: NumericalBackend | None = None,
) -> BatchedExactResult:
    """Reprice ordered absolute P-scenario levels in bounded NumPy slabs.

    The optional explicit CPU Torch backend accelerates only the shared
    normal optionlet payoff kernel; curve geometry and aggregation are NumPy.

    Price the authenticated base separately. Workspace limits transient
    slab arrays, not immutable input or output snapshots; retained output
    has its own byte budget. No factor substitution or scenario filtering.
    """
    if not isinstance(plan, BatchedExactPlan) or measure != "P":
        raise TypeError("typed prepared plan and explicit P measure required")
    ids = _ids(scenario_ids, base_id)
    if contains_masked_array(factor_keys):
        raise ValueError("scenario factor axis must not contain masked arrays")
    if tuple(factor_keys) != plan.factor_keys:
        raise ValueError("scenario factor axis must exactly match the ordered plan axis")
    if base_values is not None:
        if contains_masked_array(base_values):
            raise ValueError("external base levels must not contain masked arrays")
        supplied = np.asarray(base_values)
        if (supplied.dtype != np.float64 or supplied.shape != (len(plan.factor_keys),)
                or not np.array_equal(supplied, np.asarray(plan.base_values))):
            raise ValueError("external base levels differ from the authenticated plan base")
    if type(return_trade_npvs) is not bool:
        raise ValueError("return_trade_npvs must be boolean")
    if (type(workspace_bytes) is not int or workspace_bytes <= 0
            or type(max_output_bytes) is not int or max_output_bytes <= 0):
        raise ValueError("positive integer workspace and output budgets required")
    n, t = len(ids), len(plan.trade_ids)
    shape = (n, len(plan.factor_keys))
    if contains_masked_array(factor_values):
        raise ValueError("scenario levels must not contain masked arrays")
    raw = factor_values.array if isinstance(factor_values, Float64Array) else np.asarray(factor_values)
    if raw.shape != shape or raw.dtype != np.float64:
        raise ValueError("scenario levels must be a float64 matrix on the explicit scenario/factor axes")
    # Bound transient slab arrays, separate from input/output storage.
    per_row = workspace_per_row(plan)
    slab_rows = min(n, workspace_bytes // per_row)
    if slab_rows < 1:
        raise ValueError("workspace cannot hold one exact pricing row; increase the explicit budget")
    output_bytes = 8 * (2 * n + t + (n * t if return_trade_npvs else 0))
    if output_bytes > max_output_bytes:
        raise ValueError("requested exact scenario output exceeds the explicit byte limit")
    values = Float64Array.from_values(factor_values, shape, name="P-scenario absolute levels")
    prepared = _PreparedSlabs(plan, optionlet_backend=optionlet_backend)
    portfolio_npvs = np.empty(n, dtype=np.float64)
    trade_npvs = np.empty((n, t), dtype=np.float64) if return_trade_npvs else None
    try:
        # Positive discount validation catches exp underflow; no row filtering.
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            base = prepared.reprice(np.asarray(plan.base_values)[None, :])[0]
            base_npv = float(np.sum(base, dtype=np.float64))
            for lo in range(0, n, slab_rows):
                hi = min(n, lo + slab_rows)
                pv = prepared.reprice(values.array[lo:hi])
                portfolio_npvs[lo:hi] = np.sum(pv, axis=1, dtype=np.float64)
                if trade_npvs is not None:
                    trade_npvs[lo:hi] = pv
            losses = base_npv - portfolio_npvs
    except FloatingPointError as exc:
        raise ValueError("nonfinite arithmetic in exact P-scenario repricing") from exc
    return BatchedExactResult(
        plan.identity, plan.risk_axis.identity, plan.reporting_currency, ids, base_id,
        plan.trade_ids, Float64Array.from_values(base, (t,), name="base trade PV"),
        base_npv, Float64Array.from_values(portfolio_npvs, (n,), name="scenario PV"),
        Float64Array.from_values(losses, (n,), name="scenario loss"),
        (Float64Array.from_values(trade_npvs, (n, t), name="scenario trade PV")
         if trade_npvs is not None else None),
        sha256(memoryview(values.array)).hexdigest(), slab_rows,
        representation=plan.representation,
        optionlet_backend=None if not plan.optionlet_count else prepared.optionlet_backend,
    )


__all__ = ["BatchedExactPlan", "BatchedExactResult", "prepare_batched_exact", "reprice_batched_exact"]
