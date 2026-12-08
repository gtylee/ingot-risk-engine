"""Par FX forward and resettable cross-currency basis helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import QuantLib as ql

from ingot.conventions.indices import IndexOverrideSpec, make_index
from ingot.adapters.risk_inputs.nonresettable_par_basis import nonresettable_par_basis
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_builders.resettable_cross_currency import value_resettable_cross_currency_basis
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_conversion import ParConversionError
from ingot.sensitivity.par_instruments import _without_todays_fixing


@dataclass(frozen=True, slots=True)
class CrossCurrencyParInstrument:
    key: RiskFactorKey
    tenor: str
    instrument: Literal["FXF", "XBS"]
    convention_id: str
    currency: str
    fx_source: str
    fx_target: str
    calendar: ql.Calendar
    settlement_days: int
    roll: int = ql.Following
    spread_index: str | None = None
    flat_index: str | None = None
    resettable: bool = True


def cross_currency_par_rate_and_pillar(
    spec: CrossCurrencyParInstrument, asof: ql.Date,
    discounts: Mapping[str, ql.YieldTermStructure],
    projections: Mapping[str, ql.YieldTermStructure],
    spots: Mapping[tuple[str, str], float],
    overrides: Mapping[str, IndexOverrideSpec],
    *, at_par: bool, value: bool = True,
) -> tuple[float, ql.Date]:
    """Price the source FXF or resettable-flat-leg basis helper, no rebuild.

    FXF forwards are instantaneous spot times the relative discount ratio.
    Resettable XBS uses the existing ORE-style resolved cashflow kernel,
    with native instantaneous FX passed to its settlement-date FX index.
    """
    try:
        source_curve, target_curve = discounts[spec.fx_source], discounts[spec.fx_target]
        spot = fx_spot_conversion_factor(spots, spec.fx_source, spec.fx_target)
    except (KeyError, ValueError) as exc:
        raise ParConversionError("cross-currency par helper lacks selected market dependencies") from exc
    start = spec.calendar.advance(spec.calendar.adjust(asof), spec.settlement_days,
                                  ql.Days, spec.roll)
    maturity = spec.calendar.advance(start, ql.Period(spec.tenor), spec.roll)
    if spec.instrument == "FXF":
        if not value:
            return 0.0, maturity
        return spot * source_curve.discount(maturity) / target_curve.discount(maturity), maturity
    if not at_par or spec.spread_index is None or spec.flat_index is None:
        raise ParConversionError("cross-currency par basis requires at-par term coupons")
    if not value and spec.resettable:
        return 0.0, maturity
    try:
        spread = make_index(spec.spread_index, forwarding_curve=projections[spec.spread_index],
                            override=overrides.get(spec.spread_index))
        flat = make_index(spec.flat_index, forwarding_curve=projections[spec.flat_index],
                          override=overrides.get(spec.flat_index))
    except (KeyError, ValueError) as exc:
        raise ParConversionError("cross-currency basis helper lacks configured projection indices") from exc
    if not spec.resettable:
        return nonresettable_par_basis(asof=asof,start=start,maturity=maturity,calendar=spec.calendar,
            roll=spec.roll,spread=spread,flat=flat,spread_curve=source_curve,flat_curve=target_curve,
            at_par=at_par,value=value)
    if spread.tenor() != flat.tenor():
        raise ParConversionError("unequal-tenor cross-currency reset schedule is outside this scope")
    with _without_todays_fixing(spread, asof), _without_todays_fixing(flat, asof):
        quote = value_resettable_cross_currency_basis(
            source_currency=spec.fx_source, target_currency=spec.fx_target,
            fx_source_currency=spec.fx_source, fx_target_currency=spec.fx_target,
            spot_conversion=spot, reset_reference_date=start,
            start_date=start, maturity_date=maturity,
            settlement_days=spec.settlement_days, calendar=spec.calendar,
            fx_calendar=spec.calendar, roll=spec.roll, coupon_tenor=spread.tenor(),
            reference_index=spread, reset_index=flat,
            source_discount=source_curve, target_discount=target_curve,
        ).fair_spread
    return quote, maturity
