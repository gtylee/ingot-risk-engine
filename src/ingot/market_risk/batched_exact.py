"""Prepared exact P-scenario pricing for bounded native linear portfolios.

Input coordinates are ABSOLUTE built continuously compounded zero-rate nodes
(decimal rates) and explicitly oriented positive FX spot levels. This is
deterministic same-as-of repricing under a caller's P-scenario distribution,
not Q-measure XVA simulation, a model-path approximation, or quote bootstrap.
Unsupported inputs require an independent exact callback; no silent fallback.
"""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from hashlib import sha256
from math import isfinite
from typing import Mapping, Sequence

import numpy as np

from ingot.cashflows.resolved_linear_npv import prepare_fx_forward_npv
from ingot.cashflows.resolved_swap_npv import prepare_swap_npv
from ingot.domain.analytics_request import (
    AnalyticsRequest, AnalyticsSelection, Portfolio, ValuationSettings,
)
from ingot.domain.context import ValuationContext
from ingot.domain.risk_objective import RiskAxis
from ingot.domain.trades import FXForward, Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.array_storage import Float64Array
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import MarketConfiguration, MarketInputs
from ingot.numerical.log_discount import LogDiscountPoint
from ingot.risk_factors.types import RiskFactorDefinition, RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation
from ingot.market_risk._batched_exact_slabs import _PreparedSlabs, workspace_per_row


_PLAN_TOKEN = object()


@dataclass(frozen=True, slots=True)
class _Flow:
    trade: int
    payment: LogDiscountPoint
    start: LogDiscountPoint
    end: LogDiscountPoint
    accrual: float
    constant: float
    slope: float
    spread: float


@dataclass(frozen=True, slots=True)
class _FxTrade:
    trade: int
    bought: LogDiscountPoint
    sold: LogDiscountPoint
    bought_amount: float
    sold_amount: float
    bought_foreign: bool


@dataclass(frozen=True, slots=True)
class BatchedExactPlan:
    """Factory-compiled, immutable geometry and explicit base physical levels.

    Canonical unique built curve/date nodes then oriented spot quotes;
    original trade order and source-resolved coupon/delivery geometry.
    """

    context: ValuationContext
    trade_ids: tuple[str, ...]
    risk_axis: RiskAxis
    base_values: tuple[float, ...]
    node_times: tuple[float, ...]
    source_plan_ids: tuple[str, ...]
    _flows: tuple[_Flow, ...] = field(repr=False)
    _fx_trades: tuple[_FxTrade, ...] = field(repr=False)
    # One reporting conversion per original trade. (-1, False) means identity;
    # otherwise the physical factor column and whether the quote is reciprocal.
    _conversion: tuple[tuple[int, bool], ...] = field(repr=False)
    _token: InitVar[object] = None
    identity: str = field(init=False)

    def __post_init__(self, _token):
        if _token is not _PLAN_TOKEN:
            raise TypeError("use prepare_batched_exact to compile a source-bound plan")
        if (not self.trade_ids or len(set(self.trade_ids)) != len(self.trade_ids)
                or len(self.base_values) != len(self.risk_axis.keys)
                or len(self._conversion) != len(self.trade_ids)
                or not self.node_times
                or any(not isfinite(t) or t <= 0 for t in self.node_times)
                or any(not isfinite(v) for v in self.base_values)
                or any(v <= 0 for v in self.base_values[len(self.node_times):])):
            raise ValueError("invalid batched exact physical plan")
        payload = repr((
            self.context, self.trade_ids, self.risk_axis.identity,
            self.base_values, self.node_times, self.source_plan_ids,
            self._flows, self._fx_trades, self._conversion,
        ))
        object.__setattr__(self, "identity", sha256(payload.encode()).hexdigest())

    @property
    def factor_keys(self) -> tuple[RiskFactorKey, ...]:
        return self.risk_axis.keys

    @property
    def reporting_currency(self) -> str:
        return self.context.base_currency

    @property
    def cashflow_count(self) -> int:
        return len(self._flows)

    def evaluate_absolute(self, values: Mapping[RiskFactorKey, float], *,
                          workspace_bytes: int = 32*1024**2) -> ScenarioValuation:
        """One exact scenario on the complete physical axis; no factor defaults."""
        if not isinstance(values, Mapping) or set(values) != set(self.factor_keys):
            raise ValueError("exact absolute callback requires the plan's full physical axis")
        if type(workspace_bytes) is not int or workspace_bytes < workspace_per_row(self):
            raise ValueError("workspace cannot hold one exact pricing row")
        raw = tuple(values[key] for key in self.factor_keys)
        if any(isinstance(v, (bool, np.bool_)) or not isfinite(v) for v in raw):
            raise ValueError("absolute callback levels must be finite numeric values")
        row = np.asarray(raw, dtype=np.float64)[None, :]
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                npv = float(np.sum(_PreparedSlabs(self).reprice(row)[0], dtype=np.float64))
        except FloatingPointError as exc:
            raise ValueError("nonfinite arithmetic in exact P-scenario repricing") from exc
        fingerprint = sha256(self.identity.encode() + row.tobytes(order="C")).hexdigest()
        return ScenarioValuation(npv, fingerprint)


@dataclass(frozen=True, slots=True)
class BatchedExactResult:
    """Scenario PVs and loss sign (base minus scenario)."""

    plan_identity: str
    axis_identity: str
    reporting_currency: str
    scenario_ids: tuple[str | int, ...]
    base_id: str | int
    trade_ids: tuple[str, ...]
    base_trade_npvs: Float64Array
    base_npv: float
    portfolio_npvs: Float64Array
    losses: Float64Array
    trade_npvs: Float64Array | None
    values_sha256: str
    slab_rows: int
    measure: str = "P"
    representation: str = "absolute_built_zero_nodes_and_oriented_spot"

    def __post_init__(self):
        n, t = len(self.scenario_ids), len(self.trade_ids)
        arrays = (self.base_trade_npvs, self.portfolio_npvs, self.losses)
        if (self.measure != "P" or self.representation != "absolute_built_zero_nodes_and_oriented_spot"
                or not n or not t or len(set(self.trade_ids)) != t
                or _ids(self.scenario_ids, self.base_id) != self.scenario_ids
                or any(not isinstance(v, Float64Array) for v in arrays)
                or (self.trade_npvs is not None and not isinstance(self.trade_npvs, Float64Array))
                or any(not isinstance(v, str) or len(v) != 64 or
                       any(c not in "0123456789abcdef" for c in v)
                       for v in (self.plan_identity, self.axis_identity, self.values_sha256))
                or self.base_trade_npvs.shape != (t,)
                or self.portfolio_npvs.shape != (n,)
                or self.losses.shape != (n,)
                or (self.trade_npvs is not None and self.trade_npvs.shape != (n, t))
                or not isfinite(self.base_npv)
                or self.base_npv != float(np.sum(self.base_trade_npvs.array))
                or (self.trade_npvs is not None and not np.array_equal(
                    self.portfolio_npvs.array, np.sum(self.trade_npvs.array, axis=1)))
                or not np.array_equal(self.losses.array, self.base_npv - self.portfolio_npvs.array)
                or type(self.slab_rows) is not int or not 1 <= self.slab_rows <= n):
            raise ValueError("invalid batched exact scenario result")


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
) -> BatchedExactPlan:
    """Compile existing native local IRS and direct-reporting deliverable FX plans.

    Reuse native local IRS geometry and direct reporting spot conversion.
    FX forwards require future contractual maturity and one reporting leg.
    Selected log-linear dated curves and historical fixings remain bound.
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
        else:
            raise UnsupportedAnalyticsError(
                "batched exact supports local fixed/term-index IRS and deliverable FX forwards only; "
                "use the independent exact callback for other products")
        trade_currencies.append(currency)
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
    except UnsupportedAnalyticsError as exc:
        raise UnsupportedAnalyticsError(
            f"{exc}; use independent exact callback for unsupported source/quote risk") from exc

    # One authenticated coordinate per physical node, including role aliases.
    nodes: dict[RiskFactorKey, tuple[RiskFactorDefinition, float, float]] = {}
    sources: dict[str, str] = {}
    for plan in (*swaps, *forwards):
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
    axis = RiskAxis(tuple(row[0] for row in rate_rows) + tuple(q.definition for q in ordered_spots))
    base = tuple(row[2] for row in rate_rows) + tuple(q.rate for q in ordered_spots)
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
    conversions = tuple(
        (-1, False) if currency == reporting else (
            axis_positions[spot_by_currency[currency].definition.key],
            spot_by_currency[currency].base_currency == reporting)
        for currency in trade_currencies
    )
    # Stable sort retains original coupon order within each original trade.
    flows.sort(key=lambda flow: flow.trade)
    receipts = (*tuple(plan.identity for plan in (*swaps, *forwards)),
                sha256(repr(ordered_spots).encode()).hexdigest())
    return BatchedExactPlan(context, trade_ids, axis, base, times, receipts,
                           tuple(flows), tuple(fx), conversions, _PLAN_TOKEN)



def _ids(scenario_ids, base_id):
    ids = tuple(scenario_ids)
    valid = lambda item: (type(item) is int or isinstance(item, str) and bool(item.strip()))
    if (not ids or not valid(base_id) or any(not valid(item) for item in ids)
            or len(set(ids)) != len(ids) or base_id in ids):
        raise ValueError("scenario and explicit base IDs must be nonempty and unique")
    return ids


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
) -> BatchedExactResult:
    """Reprice ordered absolute P-scenario levels in bounded NumPy slabs.

    Price the authenticated base separately. Workspace limits transient
    slab arrays, not immutable input or output snapshots; retained output
    has its own byte budget. No factor substitution or scenario filtering.
    """
    if not isinstance(plan, BatchedExactPlan) or measure != "P":
        raise TypeError("typed prepared plan and explicit P measure required")
    ids = _ids(scenario_ids, base_id)
    if tuple(factor_keys) != plan.factor_keys:
        raise ValueError("scenario factor axis must exactly match the ordered plan axis")
    if base_values is not None:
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
    raw = factor_values.array if isinstance(factor_values, Float64Array) else np.asarray(factor_values)
    if (raw.shape != shape or raw.dtype != np.float64 or np.ma.isMaskedArray(factor_values)):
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
    prepared = _PreparedSlabs(plan)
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
    )


__all__ = ["BatchedExactPlan", "BatchedExactResult", "prepare_batched_exact", "reprice_batched_exact"]
