"""Resolve and rebind the physical sources used by native nonlinear pricing."""
from __future__ import annotations

from dataclasses import replace
from math import exp, isclose, log
from types import MappingProxyType

from ingot.conventions.daycounts import year_fraction
from ingot.domain.risk_objective import RiskAxis
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx_spot import FxSpotQuote
from ingot.products.callable_bond_terms import CallableBondContract, HullWhiteCallableModel
from ingot.products.convertible_terms import ConvertibleBondContract
from ingot.risk_factors import BuiltNodeKey, QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry
from ingot.risk_factors.native_keys import native_zero_node_definition, native_zero_node_factor
from .limits import finite_number


def _physical_key(kind, qualifier, representation, unit, currency, source, *, coordinate=()):
    return RiskFactorDefinition(RiskFactorKey(kind, qualifier, coordinate), representation,
                                unit, currency, "native_nonlinear_stress", source)


def _flat_definition(curve):
    return _physical_key("ZERO_RATE", curve.curve_id, "continuous_flat_zero_rate", "decimal_rate",
                         curve.currency, BuiltNodeKey(f"{curve.curve_id}/flat"),
                         coordinate={"shape": "flat"})


def _spot_definition(spot):
    return _physical_key("EQUITY_SPOT", spot.underlying_id, "equity_spot", spot.currency,
                         spot.currency, QuoteKey(spot.quote_id), coordinate={"currency": spot.currency})


def _equity_vol_definition(point):
    return _physical_key("EQUITY_VOLATILITY", point.underlying_id, "selected_black_volatility",
                         "decimal_volatility", point.currency, QuoteKey(point.quote_id),
                         coordinate={"currency": point.currency, "expiry": point.expiry,
                                     "strike": point.strike, "underlying": point.underlying_id})


def _issuer_definition(quote):
    return _physical_key("CREDIT_SPREAD", quote.security_id, "issuer_credit_spread", "decimal_spread",
                         quote.currency, QuoteKey(quote.quote_id), coordinate={"spread_type": "issuer"})


def _security_definition(security, currency):
    return _physical_key("CREDIT_SPREAD", security.security_id, "security_discount_spread", "decimal_spread",
                         currency, BuiltNodeKey(f"security/{security.security_id}/discount-spread"),
                         coordinate={"spread_type": "security_discount"})


def _model_definition(selection, currency, parameter):
    model = "HullWhite" if isinstance(selection.model, HullWhiteCallableModel) else "G2"
    return _physical_key("VOLATILITY", selection.security_id, "short_rate_model_coefficient",
                         "decimal_rate_per_sqrt_year", currency,
                         BuiltNodeKey(f"security/{selection.security_id}/{model}/{parameter}"),
                         coordinate={"model": model, "parameter": parameter})


def _vol_parameters(selection):
    return (("volatility",) if isinstance(selection.model, HullWhiteCallableModel)
            else ("volatility_a", "volatility_b"))


def _curve_rates(curve):
    asof = curve.knots[0][0]
    return tuple(-log(df) / year_fraction(curve.day_count, asof, day) for day, df in curve.knots[1:])


def _flat_rate(curve):
    rates = _curve_rates(curve)
    if any(not isclose(value, rates[-1], rel_tol=0., abs_tol=1e-12) for value in rates):
        raise UnsupportedAnalyticsError(f"TF/CRR stress requires an explicitly flat curve: {curve.curve_id}")
    return rates[-1]


def _spot_inventory(spots, context, currencies):
    # Exactly one directly reported pair for each foreign trade currency.
    selected = {}
    for spot in spots:
        if (type(spot) is not FxSpotQuote or spot.asof != context.asof
                or context.base_currency not in (spot.base_currency, spot.quote_currency)):
            raise ValueError("nonlinear stress requires same-asof direct reporting FX spots")
        foreign = next(ccy for ccy in (spot.base_currency, spot.quote_currency) if ccy != context.base_currency)
        if foreign in selected:
            raise ValueError("duplicate or reciprocal reporting FX spot")
        selected[foreign] = spot
    if set(selected) != currencies - {context.base_currency}:
        raise ValueError("FX spots must cover exactly the foreign portfolio currencies")
    return tuple(sorted(selected.values(), key=lambda spot: spot.definition.key.sort_key))


def _inventory(portfolio, market, products, spots):
    selected_curves, flat_curves, definitions, values = set(), set(), {}, {}
    security_currencies = {}

    def register(definition, value):
        key = definition.key
        value = finite_number(value, "physical base level")
        if key in definitions and (definitions[key] != definition or values[key] != value):
            raise ValueError(f"conflicting physical pricing source {key!r}")
        definitions[key], values[key] = definition, value

    for trade in portfolio.trades:
        if isinstance(trade, (CallableBondContract, ConvertibleBondContract)):
            before = security_currencies.setdefault(trade.security_id, trade.currency)
            if before != trade.currency:
                raise ValueError("one security ID cannot bind multiple local currencies")
        if isinstance(trade, CallableBondContract):
            bond = trade.bond
            selected_curves.update((bond.reference_curve_id, bond.income_curve_id or bond.reference_curve_id))
            security = next((row for row in products.bond_security if row.security_id == trade.security_id), None)
            if security is not None:
                register(_security_definition(security, trade.currency), security.security_spread)
            if any(event.exercise_date > market.asof for event in trade.exercises):
                selection = next(row for row in products.callable_models if row.security_id == trade.security_id)
                for parameter in _vol_parameters(selection):
                    register(_model_definition(selection, trade.currency, parameter), getattr(selection.model, parameter))
            continue
        equity = products.equity_for(trade)
        register(_spot_definition(equity.spot), equity.spot.value)
        selected_curves.update((equity.discount_curve_id, equity.dividend_curve_id,
                                equity.forecast_curve_id or equity.discount_curve_id))
        if isinstance(trade, ConvertibleBondContract):
            config = products.convertible_for(trade)
            point = equity.volatility_by_quote_id(config.volatility_quote_id)
            register(_issuer_definition(config.issuer_spread), config.issuer_spread.spread)
            # The native TF/CRR engine has constant coefficients. One flat
            # level per curve is shared by every product selecting the curve.
            flat_curves.update((equity.discount_curve_id, equity.dividend_curve_id))
        else:
            point = equity.volatility_for(trade)
        register(_equity_vol_definition(point), point.volatility)
    for curve in market.curves:
        if curve.curve_id not in selected_curves:
            continue
        if curve.curve_id in flat_curves:
            register(_flat_definition(curve), _flat_rate(curve))
        else:
            for (day, _), rate in zip(curve.knots[1:], _curve_rates(curve), strict=True):
                register(native_zero_node_definition(curve.curve_id, curve.currency, day), rate)
    for spot in spots:
        register(spot.definition, spot.rate)
    registry = RiskFactorRegistry(definitions.values())
    axis = RiskAxis(tuple(registry.resolve(key) for key in registry.keys))
    return axis, tuple(values[key] for key in axis.keys), MappingProxyType(security_currencies)


def _shocked_curves(market, changes):
    curves = []
    for curve in market.curves:
        flat = _flat_definition(curve).key
        if flat in changes:
            updates = {day: changes[flat] for day, _ in curve.knots[1:]}
        else:
            updates = {day: changes[key] for day, _ in curve.knots[1:]
                       if (key := native_zero_node_factor(curve.curve_id, day)) in changes}
        # Preserve unchanged discount factors bit-for-bit, even at zero shock.
        if updates:
            try:
                knots = tuple((day, exp(-updates[day] * year_fraction(curve.day_count, market.asof, day))
                               if day in updates else df) for day, df in curve.knots)
            except OverflowError as exc:
                raise ValueError("stressed dated curve produces a nonfinite discount factor") from exc
            curve = replace(curve, knots=knots)
        curves.append(curve)
    return replace(market, curves=tuple(curves))


def _shocked_products(products, changes, security_currencies):
    equities = []
    for row in products.equities:
        spot = row.spot
        key = _spot_definition(spot).key
        if key in changes:
            spot = replace(spot, value=changes[key])
        points = tuple(replace(point, volatility=changes[key])
                       if (key := _equity_vol_definition(point).key) in changes else point
                       for point in row.volatility_points)
        equities.append(replace(row, spot=spot, volatility_points=points))
    securities, models, convertibles = [], [], []
    for row in products.bond_security:
        ccy = security_currencies.get(row.security_id)
        if ccy is not None and (key := _security_definition(row, ccy).key) in changes:
            row = replace(row, security_spread=changes[key])
        securities.append(row)
    for row in products.callable_models:
        ccy = security_currencies.get(row.security_id)
        updates = ({} if ccy is None else {parameter: changes[key] for parameter in _vol_parameters(row)
                   if (key := _model_definition(row, ccy, parameter).key) in changes})
        models.append(replace(row, model=replace(row.model, **updates)) if updates else row)
    for row in products.convertibles:
        key = _issuer_definition(row.issuer_spread).key
        convertibles.append(replace(row, issuer_spread=replace(row.issuer_spread, spread=changes[key]))
                            if key in changes else row)
    return replace(products, equities=tuple(equities), bond_security=tuple(securities),
                   callable_models=tuple(models), convertibles=tuple(convertibles))
