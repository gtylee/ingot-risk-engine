"""Apply one absolute ORE historical scenario to a plain EUR/USD deliverable."""
from dataclasses import replace
from math import exp, log

import QuantLib as ql

from ingot.adapters.market_inputs.ore_physical_fx_market import PAIR
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.domain import EvaluatedFXForward, FXForward
from ingot.errors import UnsupportedInputError
from ingot.market.build import normalize_fx_spot
from ingot.market.contracts import compile_cashflow_specs
from ingot.market.evaluation import evaluate_cashflows
from ingot.market.tenor_discount_spread import TenorDiscountSpread
from ingot.pricing import price


def _mark(request, market, live, forward):
    flows = evaluate_cashflows(request, live, market)
    evaluated, = (row for row in flows if isinstance(row, EvaluatedFXForward))
    legs = []
    for currency, amount, df, fx in (
        (forward.bought_currency, forward.bought_amount,
         evaluated.bought_discount_factor, evaluated.bought_fx_to_base),
        (forward.sold_currency, -forward.sold_amount,
         evaluated.sold_discount_factor, evaluated.sold_fx_to_base),
    ):
        legs.append(dict(currency=currency, amount=amount, pay_date=str(evaluated.maturity),
                         discount_factor=df, fx_to_base=fx, pv_base=amount * df * fx))
    return price(request.context, request.portfolio, flows, market).npvs, legs


def replay_historical_fx(request, market, tenors, keys, before, after, discount_role):
    """Rebuild the two absolute tenor curves, with FX quoted in EUR per USD."""
    asof = request.context.asof
    raw_pair = PAIR[::-1]
    fx_key = f"FXSpot/{''.join(raw_pair)}/0"
    convention = resolve_fx_spot_convention(request.conventions_file, raw_pair)
    direct = resolve_fx_spot_convention(request.conventions_file, PAIR)
    if (convention.spot_days, convention.advance_calendar) != (direct.spot_days, direct.advance_calendar):
        raise UnsupportedInputError("historical EUR/USD requires symmetric FX normalization conventions")
    if fx_key not in keys or [key for key in keys if key.startswith("FXSpot/")] != [fx_key]:
        raise UnsupportedInputError("historical EUR/USD requires the single native USDEUR FX coordinate")

    bases = {fx_key: 1. / market.fx_spots_raw[PAIR]}
    grids = {}
    for currency, curve in market.discount_curves.items():
        if market.provenance[f"discount:{currency}"]["object_reference"] != discount_role.get(currency):
            raise UnsupportedInputError("historical discount role differs from ordinary pricing")
        origin = curve.referenceDate()
        if origin.to_date() != asof:
            raise UnsupportedInputError("target discount reference date differs from replay as-of")
        dates = (origin, *(origin + ql.Period(tenor.source) for tenor in tenors))
        if any(a >= b for a, b in zip(dates, dates[1:])):
            raise UnsupportedInputError("yield tenors must resolve to strictly increasing positive dates")
        grid_keys = tuple(f"DiscountCurve/{currency}/{i}" for i in range(len(tenors)))
        if not set(grid_keys) <= set(keys):
            raise UnsupportedInputError(f"{currency} discount curve absent from historical inventory")
        grids[currency] = (curve, dates, grid_keys)
        bases.update({key: curve.discount(day) for key, day in zip(grid_keys, dates[1:], strict=True)})

    targets = {}
    factors = []
    for key, a, b in zip(keys, before, after, strict=True):
        is_fx = key == fx_key
        move = b / a - 1. if is_fx else log(b / a)
        base = bases.get(key)
        level = None if base is None else base * (1. + move if is_fx else exp(move))
        if level is not None:
            targets[key] = level
        usage = "fx_spot_eur_per_usd" if is_fx else "discount" if base is not None else "not consumed"
        factors.append(dict(key=key, start=a, end=b, return_type="relative" if is_fx else "log",
                            move=move, base=base, target=level, use=usage))

    forward, = (trade for trade in request.portfolio if isinstance(trade, FXForward))
    specs = compile_cashflow_specs(request, index_overrides=market.index_overrides)
    live = tuple(row for row in specs if row.pay_date > asof)
    marks = []
    for levels in (bases, targets):
        curves = {currency: TenorDiscountSpread(
            ql.FlatForward(dates[0], 0., curve.dayCounter()), dates,
            (1., *(levels[key] for key in grid_keys)),
        ) for currency, (curve, dates, grid_keys) in grids.items()}
        raw = levels[fx_key]
        fx_asof = normalize_fx_spot(asof, raw_pair, raw, convention, curves)
        marks.append(_mark(request, replace(
            market, discount_curves=curves,
            fx_spots_raw={raw_pair: raw}, fx_spots_asof={raw_pair: fx_asof},
        ), live, forward))
    (base_npvs, base_legs), (target_npvs, target_legs) = marks
    return dict(
        discount_references={currency: discount_role[currency] for currency in grids},
        curve_grids={currency: [str(day.to_date()) for day in dates]
                     for currency, (_, dates, _) in grids.items()},
        factor_inventory=factors,
        trades={key: dict(base=value, shocked=target_npvs[key], pnl=target_npvs[key] - value)
                for key, value in base_npvs.items()},
        fx_legs={forward.trade_id: dict(base=base_legs, shocked=target_legs)},
    )
