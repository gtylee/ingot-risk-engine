"""Normal and Black cap/floor pricing on explicitly typed optionlet surfaces."""
from __future__ import annotations
from math import isfinite, sqrt
from datetime import timedelta
from contextlib import nullcontext
import QuantLib as ql
from ingot.errors import UnsupportedInputError
from ingot.domain import ValuationContext
from ingot.market.fx import fx_spot_conversion_factor
from .conventions import _qldate, _day_counter
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.conventions.indices import make_index
from .contracts import CapFloorContract, CapFloorOptionletValue, CapFloorValuation
from .surface import CapFloorMarket
from .overnight import forward_overnight_optionlet, overnight_optionlet_history


def _price_capfloor_at_asof(context: ValuationContext, contract: CapFloorContract, built_market: object,
                            capfloor_market: CapFloorMarket, *, source_coupon_mode: bool | None = None,
                            exclude_settled: bool = False) -> CapFloorValuation:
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
    try:
        fx = fx_spot_conversion_factor(built_market.fx_spots_asof, contract.currency,
                                       context.base_currency)
    except ValueError as exc:
        raise UnsupportedInputError(str(exc)) from exc
    rows: list[CapFloorOptionletValue] = []
    npv = 0.0
    call = contract.option_type == "cap"
    fixings = built_market.fixings
    if source_coupon_mode is not None and type(source_coupon_mode) is not bool:
        raise ValueError("source_coupon_mode must be bool or None")
    if type(exclude_settled) is not bool:
        raise ValueError("exclude_settled must be bool")
    index = (make_index(contract.index,forwarding_curve=forward_curve) if contract.overnight else
             make_index(contract.index,tenor=contract.index_period,override=contract.index_override)
             if source_coupon_mode is not None else None)
    # Whole-future coupons never consult historical fixings. Avoid touching
    # process-global history unless a payable coupon actually needs it.
    earliest = min((row.first_fixing_date for row in contract.optionlets
                    if row.first_fixing_date is not None
                    and row.first_fixing_date <= context.asof
                    and (not exclude_settled or row.pay_date > context.asof)), default=None)
    history = (overnight_optionlet_history(index, {
        day: value for (name, day), value in fixings.items()
        if name == contract.index and earliest <= day <= context.asof
    }) if earliest is not None else nullcontext())
    with history:
        for optionlet_no, row in enumerate(contract.optionlets, start=1):
            # ORE reports payable coupons only, preserving original leg numbering.
            if exclude_settled and row.pay_date <= context.asof:
                continue
            strike=(row.strike-row.spread)/row.gearing
            effective_volatility=None
            if contract.overnight:
                fwd,vol,effective_volatility,option_rate=forward_overnight_optionlet(context,contract,row,index,surface)
                fixing_value=fwd
            else:
                fixing_value = row.fixing_value
                market_fixing = fixings.get((contract.index, row.fixing_date))
                # ORE coupons forecast today's missing fixing, with no time value.
                # Keep the standalone strict-fixing contract unless the caller
                # explicitly requests the source ORE coupon projection policy.
                today_project = (source_coupon_mode is not None and row.fixing_date == context.asof
                                 and market_fixing is None)
                if row.fixing_date <= context.asof and not today_project:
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
                    index_accrual = row.index_accrual
                    if index is not None:
                        start, end, index_accrual = ql_ibor_coupon_projection_period(
                            index, _qldate(row.fixing_date), end, fixing_days=contract.fixing_days,
                            at_par=source_coupon_mode)
                    fwd = (float(forward_curve.discount(start)) / float(forward_curve.discount(end)) - 1.0) / index_accrual
                    # ORE's cashflow report records the projected fixing as fixingValue.
                    fixing_value = fwd
                    effective_strike = (row.strike - row.spread) / row.gearing
                    vol = 0.0 if today_project else surface.volatility(row.fixing_date, effective_strike)
                strike = (row.strike - row.spread) / row.gearing
                is_call = call if row.gearing > 0 else not call
                stddev = vol * sqrt(max(0.0, _day_counter(surface.day_counter).yearFraction(
                    _qldate(context.asof), _qldate(row.fixing_date))))
                option = ql.Option.Call if is_call else ql.Option.Put
                if surface.volatility_type == "Normal":
                    unit = ql.bachelierBlackFormula(option, strike, fwd, stddev)
                else:
                    if stddev == 0.:
                        unit = max(fwd-strike if is_call else strike-fwd,0.)
                    else:
                        unit = ql.blackFormula(option, strike, fwd, stddev,1.,surface.displacement)
                option_rate = abs(row.gearing) * float(unit)
            amount = contract.position * row.notional * row.coupon_accrual * option_rate
            accrued_amount = 0.0
            if contract.overnight and row.coupon_start < context.asof <= row.pay_date:
                accrued_fraction = _day_counter(contract.coupon_day_count).yearFraction(
                    _qldate(row.coupon_start), _qldate(min(context.asof, row.coupon_end)))
                accrued_amount = contract.position * row.notional * option_rate * accrued_fraction
            df = float(discount.discount(_qldate(row.pay_date)))
            pv = amount * df
            if (not all(isfinite(x) for x in (fwd, vol, option_rate, amount, df, pv))
                    or (effective_volatility is not None and not 0.<=effective_volatility<=vol)):
                raise ValueError(f"non-finite cap/floor optionlet valuation for {contract.trade_id}")
            quote_date=(max(row.first_fixing_date, context.asof + timedelta(days=1))
                        if contract.overnight else row.fixing_date)
            source_ids = surface.source_quote_ids(quote_date, strike) if row.fixing_date > context.asof else ()
            ids = tuple(dict.fromkeys((*row.quote_ids, *source_ids)))
            rows.append(CapFloorOptionletValue(
                fixing_date=row.fixing_date, forward=fwd, volatility=vol,
                option_rate=option_rate, amount=amount, discount_factor=df,
                present_value=pv, quote_ids=ids, optionlet_no=optionlet_no,
                position=contract.position, pay_date=row.pay_date,
                coupon_start=row.coupon_start, coupon_end=row.coupon_end,
                coupon_accrual=row.coupon_accrual, index_accrual=row.index_accrual,
                notional=row.notional, strike=row.strike, fixing_value=fixing_value,
                effective_volatility=effective_volatility, accrued_amount=accrued_amount,
            ))
            npv += pv
    return CapFloorValuation(contract.trade_id, contract.currency, npv, npv * fx, tuple(rows), fx)


def price_capfloor(context: ValuationContext, contract: CapFloorContract, built_market: object,
                   capfloor_market: CapFloorMarket, *, source_coupon_mode: bool | None = None,
                   exclude_settled: bool = False) -> CapFloorValuation:
    """Price without file access, restoring QuantLib's global date afterward."""
    if context.asof != built_market.asof:
        raise ValueError("valuation context and built market as-of dates differ")
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    settings.evaluationDate = _qldate(context.asof)
    try:
        return _price_capfloor_at_asof(context, contract, built_market, capfloor_market,
                                        source_coupon_mode=source_coupon_mode,
                                        exclude_settled=exclude_settled)
    finally:
        settings.evaluationDate = old_evaluation_date
