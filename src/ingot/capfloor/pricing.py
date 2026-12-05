"""Bachelier cap/floor pricing and cashflow assembly."""
from __future__ import annotations
from math import erf, exp, isfinite, pi, sqrt
import QuantLib as ql
from ingot.adapters.ore_input import UnsupportedInputError
from ingot.domain import ValuationContext
from .conventions import _qldate
from .contracts import CapFloorContract, CapFloorOptionletValue, CapFloorValuation
from .surface import CapFloorMarket


def _normal_option_rate(forward: float, strike: float, stddev: float, is_call: bool) -> float:
    """Return the undiscounted Bachelier rate option value for one optionlet."""
    intrinsic = max((forward - strike) if is_call else (strike - forward), 0.0)
    if stddev <= 0:
        return intrinsic
    d = (forward - strike) / stddev
    pdf = exp(-0.5 * d * d) / sqrt(2.0 * pi)
    cdf = 0.5 * (1.0 + erf(d / sqrt(2.0)))
    return (forward - strike) * cdf + stddev * pdf if is_call else (strike - forward) * (1.0 - cdf) + stddev * pdf


def _price_capfloor_at_asof(context: ValuationContext, contract: CapFloorContract, built_market: object,
                            capfloor_market: CapFloorMarket) -> CapFloorValuation:
    """Price optionlets and sum signed, discounted coupon contributions.

    ``position`` controls long/short and cap/floor controls call/put payoff.
    The option rate is multiplied by gearing, notional and coupon accrual;
    discounting occurs once at the pay date. Index accrual is used only for
    projecting the forward.
    """
    if context.asof != built_market.asof:
        raise ValueError("valuation context and built market as-of dates differ")
    try:
        discount = built_market.discount_curves[contract.currency]
        forward_curve = built_market.forwarding_curves[contract.index]
    except KeyError as exc:
        raise UnsupportedInputError(f"missing built curve for cap/floor {contract.trade_id}") from exc
    surface = capfloor_market.surface(contract.index)
    base = context.base_currency
    if contract.currency == base:
        fx = 1.0
    else:
        spots = built_market.fx_spots_asof
        if (contract.currency, base) in spots:
            fx = float(spots[(contract.currency, base)])
        elif (base, contract.currency) in spots:
            fx = 1.0 / float(spots[(base, contract.currency)])
        else:
            raise UnsupportedInputError(f"missing as-of FX spot {contract.currency}/{base}")
    rows: list[CapFloorOptionletValue] = []
    npv = 0.0
    call = contract.option_type == "cap"
    fixings = built_market.fixings
    for optionlet_no, row in enumerate(contract.optionlets, start=1):
        fixing_value = row.fixing_value
        if row.fixing_date <= context.asof:
            market_fixing = fixings.get((contract.index, row.fixing_date))
            if market_fixing is None:
                raise UnsupportedInputError(f"missing fixing for {contract.index} on or before valuation date {row.fixing_date}")
            if not isfinite(float(market_fixing)):
                raise ValueError(f"invalid built-market fixing for {contract.index} on {row.fixing_date}")
            if fixing_value is not None and abs(float(fixing_value) - float(market_fixing)) > 1.0e-12:
                raise ValueError(f"contract fixing disagrees with built-market fixing for {contract.index} on {row.fixing_date}")
            fixing_value = float(fixing_value) if fixing_value is not None else float(market_fixing)
            fwd = fixing_value
            vol = 0.0
        elif fixing_value is not None:
            raise UnsupportedInputError(f"future fixing value is not permitted for {contract.index} on {row.fixing_date}")
        else:
            start, end = _qldate(row.coupon_start), _qldate(row.coupon_end)
            fwd = (float(forward_curve.discount(start)) / float(forward_curve.discount(end)) - 1.0) / row.index_accrual
            # ORE's cashflow report records the projected fixing as fixingValue.
            fixing_value = fwd
            effective_strike = (row.strike - row.spread) / row.gearing
            vol = surface.volatility(row.fixing_date, effective_strike)
        strike = (row.strike - row.spread) / row.gearing
        is_call = call if row.gearing > 0 else not call
        stddev = vol * sqrt(max(0.0, (row.fixing_date - context.asof).days / 365.0))
        option_rate = abs(row.gearing) * float(ql.bachelierBlackFormula(
            ql.Option.Call if is_call else ql.Option.Put, strike, fwd, stddev))
        amount = contract.position * row.notional * row.coupon_accrual * option_rate
        df = float(discount.discount(_qldate(row.pay_date)))
        pv = amount * df
        if not all(isfinite(x) for x in (fwd, vol, option_rate, amount, df, pv)):
            raise ValueError(f"non-finite cap/floor optionlet valuation for {contract.trade_id}")
        source_ids = surface.source_quote_ids(row.fixing_date, strike) if row.fixing_date > context.asof else ()
        ids = tuple(dict.fromkeys((*row.quote_ids, *source_ids)))
        rows.append(CapFloorOptionletValue(
            fixing_date=row.fixing_date, forward=fwd, volatility=vol,
            option_rate=option_rate, amount=amount, discount_factor=df,
            present_value=pv, quote_ids=ids, optionlet_no=optionlet_no,
            position=contract.position, pay_date=row.pay_date,
            coupon_start=row.coupon_start, coupon_end=row.coupon_end,
            coupon_accrual=row.coupon_accrual, index_accrual=row.index_accrual,
            notional=row.notional, strike=row.strike, fixing_value=fixing_value,
        ))
        npv += pv
    return CapFloorValuation(contract.trade_id, contract.currency, npv, npv * fx, tuple(rows))


def price_capfloor(context: ValuationContext, contract: CapFloorContract, built_market: object,
                   capfloor_market: CapFloorMarket) -> CapFloorValuation:
    """Price without file access, restoring QuantLib's global date afterward."""
    if context.asof != built_market.asof:
        raise ValueError("valuation context and built market as-of dates differ")
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    settings.evaluationDate = _qldate(context.asof)
    try:
        return _price_capfloor_at_asof(context, contract, built_market, capfloor_market)
    finally:
        settings.evaluationDate = old_evaluation_date
