"""Capture immutable measurements from live zero-inflation helpers."""
from __future__ import annotations

from math import isfinite

import QuantLib as ql

from ingot.market.inflation_evidence import (
    InflationHelperExchange, InflationPillarEvidence, ZeroInflationCalibrationEvidence,
)


def _observe_exchange(helper, pillar: InflationPillarEvidence, *, clock, frequency,
                      interpolated: bool) -> InflationHelperExchange:
    swap = helper.swap()
    fixed, indexed = tuple(swap.leg(0)), tuple(swap.leg(1))
    if (swap.numberOfLegs() != 2 or len(fixed) != 1 or len(indexed) != 1
            or fixed[0].date() != indexed[0].date()):
        raise ValueError("zero-inflation helper must have two same-date maturity exchanges")
    flow = ql.as_indexed_cashflow(indexed[0])
    if flow is None or ql.as_coupon(fixed[0]) is not None:
        raise ValueError("zero-inflation helper exchange types do not match")
    notional = float(flow.notional())
    if not isfinite(notional) or notional <= 0:
        raise ValueError("zero-inflation helper has invalid indexed notional")
    # QL's helper may carry a unit, zero-fixed-rate swap because impliedQuote()
    # needs only the index growth. Report the market fixed exchange on the
    # *same* unadjusted observation endpoints, exactly as the QL swap does.
    term = ql.inflationYearFraction(
        frequency, interpolated, clock, flow.baseDate(), flow.fixingDate(),
    )
    if not isfinite(term) or term <= 0:
        raise ValueError("zero-inflation helper has invalid observation term")
    rate = ql.InterestRate(pillar.quote_value, clock, ql.Compounded, ql.Annual)
    return InflationHelperExchange(
        pillar_date=pillar.pillar_date, quote_id=pillar.quote_id,
        pay_date=flow.date().to_date(), fixed_growth=float(rate.compoundFactor(term) - 1.0),
        indexed_growth=-float(flow.amount()) / notional, fixing_date=flow.fixingDate().to_date(),
        fixing_value=float(flow.indexFixing()),
    )


def capture_zero_inflation_evidence(*, curve, index, helpers, quotes, helper_clock,
                                    interpolated: bool) -> ZeroInflationCalibrationEvidence:
    """Inspect the live bootstrap and helpers without building any instrument."""
    linked = index.clone(ql.ZeroInflationTermStructureHandle(curve))
    base = curve.baseDate()
    pillars = []
    for helper, quote in zip(helpers, quotes, strict=True):
        pillar = helper.pillarDate()
        pillars.append(InflationPillarEvidence(
            pillar_date=pillar.to_date(), quote_id=quote.quote_id, quote_value=quote.value,
            time=float(curve.timeFromReference(pillar)),
            zero_rate=float(curve.zeroRate(pillar, ql.Period(0, ql.Days))),
            cpi=float(linked.fixing(pillar)),
        ))
    try:
        exchanges = tuple(
            _observe_exchange(
                helper, pillar, clock=helper_clock,
                frequency=index.frequency(), interpolated=interpolated,
            )
            for helper, pillar in zip(helpers, pillars, strict=True)
        )
        cashflow_blocker = ""
    except (TypeError, ValueError, RuntimeError, ArithmeticError, AttributeError) as exc:
        exchanges, cashflow_blocker = (), str(exc)
    return ZeroInflationCalibrationEvidence(
        day_counter=curve.dayCounter().name(), base_date=base.to_date(),
        base_cpi=float(linked.fixing(base)), pillars=tuple(pillars),
        exchanges=exchanges, cashflow_blocker=cashflow_blocker,
    )
