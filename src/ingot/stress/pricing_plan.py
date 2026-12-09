"""Exact native same-asof stress pricing of nonlinear securities.

Reuse existing HW/G2 callable, TF/CRR convertible and Black equity engines.
Keep built curve levels, selected quotes and model coefficients distinct.
No recalibration or surrogate; model discretization is explicit fidelity.
"""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field, replace
from math import fsum, isfinite
from typing import Mapping, Sequence

from ingot.api import run
from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.domain.analytics_request import AnalyticsRequest, AnalyticsSelection, Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.domain.equity_option import EquityOptionContract
from ingot.domain.risk_objective import RiskAxis
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import DatedCurve, MarketConfiguration, MarketInputs
from ingot.market.native_product_inputs import NativeProductMarketInputs
from ingot.market_graph.cache import stable_digest
from ingot.products.callable_bond_terms import CallableBondContract
from ingot.products.convertible_terms import ConvertibleBondContract
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation
from .domain import StressDomain
from .limits import StressFactorMetadata, finite_number
from .market import StressMarket, _market_from_exact_plan, portfolio_identity
from .search import StressCandidate, StressObjective, StressResult, _search_candidates
from .pricing_factors import _inventory, _shocked_curves, _shocked_products, _spot_inventory

_TOKEN = object()
_SCOPE = "native_fixed_coefficient_same_asof_nonlinear_repricing"
_PRODUCTS = (CallableBondContract, ConvertibleBondContract, EquityOptionContract)


@dataclass(frozen=True, slots=True, kw_only=True)
class NonlinearTradeValue:
    trade_id: str
    currency: str
    product_type: str
    local_npv: float
    reporting_fx: float
    reporting_npv: float


@dataclass(frozen=True, slots=True, kw_only=True)
class NonlinearStressValuation:
    reporting_currency: str
    trades: tuple[NonlinearTradeValue, ...]
    valuation: ScenarioValuation
    fidelity_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class NonlinearStressPlan:
    """Immutable source, active physical axis and fixed-coefficient fidelity."""
    portfolio: Portfolio
    context: ValuationContext
    market_inputs: MarketInputs
    market_configuration: MarketConfiguration
    product_market: NativeProductMarketInputs
    spots: tuple[FxSpotQuote, ...]
    settings: ValuationSettings
    risk_axis: RiskAxis
    base_values: tuple[float, ...]
    security_currencies: Mapping[str, str]
    runtime_identity: str
    _token: InitVar[object] = None
    identity: str = field(init=False)
    fidelity_id: str = field(init=False)

    def __post_init__(self, _token):
        if _token is not _TOKEN:
            raise TypeError("use prepare_nonlinear_stress_market to bind actual native pricing sources")
        object.__setattr__(self, "fidelity_id", stable_digest((
            _SCOPE, self.runtime_identity,
            tuple((row.security_id, type(row.model).__name__, row.model.time_steps)
                  for row in self.product_market.callable_models),
            tuple((row.issuer_spread.security_id, row.time_steps) for row in self.product_market.convertibles),
        )))
        object.__setattr__(self, "identity", stable_digest((
            _SCOPE, self.portfolio, self.context, self.market_inputs, self.market_configuration,
            self.product_market, self.spots, self.settings, self.risk_axis.identity,
            self.base_values, self.fidelity_id,
        )))

    @property
    def trade_ids(self):
        return tuple(row.trade_id for row in self.portfolio.trades)

    @property
    def factor_keys(self):
        return self.risk_axis.keys

    @property
    def reporting_currency(self):
        return self.context.base_currency

    @property
    def portfolio_identity(self):
        return portfolio_identity(self.portfolio)

    def evaluate_trades(self, values: Mapping[RiskFactorKey, float]) -> NonlinearStressValuation:
        """Rebuild actual native markets and re-evaluate each signed position."""
        if not isinstance(values, Mapping) or set(values) != set(self.factor_keys) or any(
                type(key) is not RiskFactorKey for key in values):
            raise ValueError("absolute physical levels must cover the exact nonlinear stress axis")
        levels = tuple(finite_number(values[key], "absolute nonlinear stress level") for key in self.factor_keys)
        if quantlib_runtime_identity() != self.runtime_identity:
            raise ValueError("QuantLib runtime changed since nonlinear stress source preparation")
        changes = {key: value for key, value, base in zip(self.factor_keys, levels, self.base_values, strict=True)
                   if value != base}
        market = _shocked_curves(self.market_inputs, changes)
        products = _shocked_products(self.product_market, changes, self.security_currencies)
        quotes = tuple(replace(spot, rate=changes[key]) if (key := spot.definition.key) in changes else spot
                       for spot in self.spots)
        fx = {(spot.base_currency, spot.quote_currency): spot.rate for spot in quotes}
        groups = {}
        for trade in self.portfolio.trades:
            groups.setdefault(trade.currency, []).append(trade)
        results = {}
        # Native public pricing is local-currency by contract; use that dispatch
        # rather than alternative valuation math or per-100 price scale.
        for ccy, trades in groups.items():
            request = AnalyticsRequest(context=ValuationContext(self.context.asof, ccy),
                portfolio=Portfolio(tuple(trades)), market=market,
                market_configuration=self.market_configuration, settings=self.settings,
                analytics=AnalyticsSelection(pricing=True, cashflows=False), product_market=products)
            priced = run(request).pricing
            factor = fx_spot_conversion_factor(fx, ccy, self.reporting_currency)
            for row in priced.trades:
                reported = row.npv * factor
                if not isfinite(reported):
                    raise ValueError("nonlinear reported monetary NPV must be finite")
                results[row.trade_id] = NonlinearTradeValue(trade_id=row.trade_id, currency=ccy,
                    product_type=row.product_type, local_npv=row.npv, reporting_fx=factor, reporting_npv=reported)
        rows = tuple(results[key] for key in self.trade_ids)
        if quantlib_runtime_identity() != self.runtime_identity:
            raise ValueError("QuantLib runtime changed during nonlinear stress repricing")
        valuation = ScenarioValuation(npv=fsum(row.reporting_npv for row in rows),
            fingerprint=stable_digest((self.identity, levels, rows)))
        return NonlinearStressValuation(reporting_currency=self.reporting_currency,
            trades=rows, valuation=valuation, fidelity_id=self.fidelity_id)

    def evaluate_absolute(self, values: Mapping[RiskFactorKey, float]) -> ScenarioValuation:
        return self.evaluate_trades(values).valuation

    # Generic callbacks cannot authenticate a prepared native plan receipt.
    evaluate_absolute._ingot_requires_typed_market_risk_bridge = True


@dataclass(frozen=True, slots=True, kw_only=True)
class NonlinearStressMarket:
    market: StressMarket
    plan: NonlinearStressPlan

    def __post_init__(self):
        if (type(self.market) is not StressMarket or type(self.plan) is not NonlinearStressPlan
                or self.market.pricing_plan_identity != self.plan.identity
                or self.market.portfolio_identity != self.plan.portfolio_identity
                or self.market.risk_axis != self.plan.risk_axis
                or self.market.trade_ids != self.plan.trade_ids
                or self.market.reporting_currency != self.plan.reporting_currency
                or tuple(float(level).hex() for level in self.market.base_values.values()) !=
                   tuple(float(level).hex() for level in self.plan.base_values)):
            raise ValueError("nonlinear stress market and pricing plan do not bind the same source")


def prepare_nonlinear_stress_market(
    *, portfolio: Portfolio, context: ValuationContext, market_inputs: MarketInputs,
    market_configuration: MarketConfiguration, product_market: NativeProductMarketInputs,
    spots: Sequence[FxSpotQuote] = (), settings: ValuationSettings = ValuationSettings(),
    metadata: Mapping[RiskFactorKey, StressFactorMetadata] | None = None,
    provenance: str = "native-nonlinear-exact-stress",
) -> NonlinearStressMarket:
    """Compile selected typed native inputs and validate actual base pricing.

    Explicit dated curves only. Fixed calibration/exercise model coefficients
    except for the explicit volatility coefficient axes; no new calibration,
    scenario dynamics, Bermudan swaptions, linear book or hazard model implied.
    Lattice step counts are fixed; prepare a separate fine-step plan to test
    numerical convergence.
    """
    if any(type(value) is not cls for value, cls in (
            (portfolio, Portfolio), (context, ValuationContext), (market_inputs, MarketInputs),
            (market_configuration, MarketConfiguration), (product_market, NativeProductMarketInputs),
            (settings, ValuationSettings))):
        raise TypeError("typed portfolio, context, market and product inputs required")
    if any(type(trade) not in _PRODUCTS for trade in portfolio.trades):
        raise UnsupportedAnalyticsError("nonlinear stress supports callable/puttable, convertible and European equity options only")
    if market_inputs.asof != context.asof or any(type(curve) is not DatedCurve for curve in market_inputs.curves):
        raise UnsupportedAnalyticsError("nonlinear built-node stress requires matching asof and explicit dated curves, not calibration recipes")
    selected = _spot_inventory(tuple(spots), context, {trade.currency for trade in portfolio.trades})
    for trade in portfolio.trades:
        product_market.validate_trade(trade, market_inputs, market_configuration)
        if isinstance(trade, ConvertibleBondContract) and trade.bond.income_curve_id not in {
                None, trade.bond.reference_curve_id}:
            raise UnsupportedAnalyticsError("TF/CRR stress cannot ignore an independent bond income curve")
    axis, base, currencies = _inventory(portfolio, market_inputs, product_market, selected)
    plan = NonlinearStressPlan(portfolio=portfolio, context=context, market_inputs=market_inputs,
        market_configuration=market_configuration, product_market=product_market, spots=selected,
        settings=settings, risk_axis=axis, base_values=base, security_currencies=currencies,
        runtime_identity=quantlib_runtime_identity(), _token=_TOKEN)
    market = _market_from_exact_plan(portfolio, plan, metadata=metadata, provenance=provenance)
    # A typed receipt must validate actual market/contract schedules at base.
    plan.evaluate_absolute(market.base_values)
    return NonlinearStressMarket(market=market, plan=plan)


def search_nonlinear_stress_candidates(
    domain: StressDomain, *, prepared: NonlinearStressMarket,
    candidates: Sequence[StressCandidate], objective: StressObjective = StressObjective(),
    max_candidates: int = 10_000,
) -> StressResult:
    """Exactly rank supplied feasible candidates at the bound lattice fidelity."""
    if type(domain) is not StressDomain or type(prepared) is not NonlinearStressMarket:
        raise TypeError("typed stress domain and prepared nonlinear source required")
    if domain.market.identity != prepared.market.identity:
        raise ValueError("stress domain does not bind this exact nonlinear valuation source")
    return _search_candidates(domain, candidates=candidates, objective=objective,
        evaluate=prepared.plan.evaluate_absolute, max_candidates=max_candidates, evaluation_mode=_SCOPE)


__all__ = ["NonlinearTradeValue", "NonlinearStressValuation", "NonlinearStressPlan",
           "NonlinearStressMarket", "prepare_nonlinear_stress_market", "search_nonlinear_stress_candidates"]
