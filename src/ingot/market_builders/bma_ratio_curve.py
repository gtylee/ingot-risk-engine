"""Bootstrap an ORE-style SIFMA BMA ratio curve with QuantLib cashflows."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class BmaRatioQuote:
    quote_key: str
    bma_period: ql.Period
    tenor: ql.Period
    ratio: float


@dataclass(frozen=True, slots=True)
class BmaRatioPillar:
    quote_key: str
    quote: float
    maturity: date
    implied_quote: float
    residual: float


def _schedule(
    start: ql.Date,
    end: ql.Date,
    tenor: ql.Period,
    calendar: ql.Calendar,
    convention: int,
) -> ql.Schedule:
    return ql.Schedule(
        start,
        end,
        tenor,
        calendar,
        convention,
        convention,
        ql.DateGeneration.Backward,
        False,
    )


def _last_relevant_date(
    swap: ql.BMASwap,
    *,
    bma_index: ql.BMAIndex,
    bma_calendar: ql.Calendar,
    index: ql.IborIndex,
) -> ql.Date:
    """Match `BMASwapRateHelper`'s LastRelevantDate rule in ORE's source."""
    bma_maturity = bma_calendar.adjust(swap.bmaLeg()[-1].date(), ql.Following)
    weekday = bma_maturity.weekday()
    days_to_next_wednesday = 11 - weekday if weekday >= ql.Wednesday else ql.Wednesday - weekday
    next_wednesday = bma_maturity + days_to_next_wednesday
    next_fixing = bma_index.fixingCalendar().adjust(next_wednesday)
    bma_relevant = bma_index.valueDate(next_fixing)

    last_index_coupon = ql.as_floating_rate_coupon(swap.liborLeg()[-1])
    index_relevant = index.maturityDate(last_index_coupon.fixingDate())
    return max(bma_relevant, index_relevant)


def bootstrap_bma_ratio_curve(
    asof: ql.Date,
    quotes: Sequence[BmaRatioQuote],
    *,
    discount_curve: ql.YieldTermStructure,
    projection_curve: ql.YieldTermStructure,
    index: ql.IborIndex,
    bma_settlement_days: int,
    index_settlement_days: int,
    index_payment_period: ql.Period,
    bma_schedule_convention: int,
    residual_limit: float = 1e-8,
) -> tuple[ql.YieldTermStructure, tuple[BmaRatioPillar, ...]]:
    """Solve the configured LIBOR/SIFMA ratio quotes sequentially.

    The Python QuantLib binding exposes BMASwap with separately configured
    schedules, but its BMASwapRateHelper overload does not expose ORE's
    separate index payment period. This builder therefore bootstraps the same
    QuantLib BMASwap cashflows directly and uses QuantLib's Brent solver. Each
    quote carries its source BMA leg period from the BMA_SWAP quote term.
    """
    rows = tuple(quotes)
    if (
        asof.serialNumber() <= 0
        or not rows
        or not isinstance(index, ql.IborIndex)
        or not isinstance(discount_curve, ql.YieldTermStructure)
        or not isinstance(projection_curve, ql.YieldTermStructure)
        or discount_curve.referenceDate() != asof
        or projection_curve.referenceDate() != asof
        or bma_settlement_days < 0
        or index_settlement_days < 0
        or index_payment_period.length() <= 0
        or bma_schedule_convention not in {
            ql.Following,
            ql.ModifiedFollowing,
            ql.Preceding,
            ql.ModifiedPreceding,
            ql.Unadjusted,
        }
        or not math.isfinite(residual_limit)
        or residual_limit <= 0
        or any(
            not row.quote_key
            or not isinstance(row.bma_period, ql.Period)
            or row.bma_period.length() <= 0
            or not isinstance(row.tenor, ql.Period)
            or row.tenor.length() <= 0
            or not math.isfinite(row.ratio)
            for row in rows
        )
    ):
        raise ValueError("valid as-of, curve dependencies, conventions and BMA ratio quotes are required")

    bma_base = ql.BMAIndex()
    bma_calendar = bma_base.fixingCalendar()
    index_calendar = index.fixingCalendar()
    joint_calendar = ql.JointCalendar(bma_calendar, index_calendar, ql.JoinHolidays)
    reference_date = joint_calendar.adjust(asof)
    bma_start = bma_calendar.advance(
        reference_date, bma_settlement_days, ql.Days, ql.Following
    )
    index_start = index_calendar.advance(
        reference_date, index_settlement_days, ql.Days, ql.Following
    )

    discount_handle = ql.YieldTermStructureHandle(discount_curve)
    # The separately resolved projection curve is authoritative. Clone the
    # supplied convention index onto that curve so an unrelated forwarding
    # handle carried by the caller cannot alter the BMA helper economics.
    forecast_index = index.clone(ql.YieldTermStructureHandle(projection_curve))
    bma_curve_handle = ql.RelinkableYieldTermStructureHandle()
    bma_index = ql.BMAIndex(bma_curve_handle)

    instruments: list[tuple[ql.Date, BmaRatioQuote, ql.BMASwap]] = []
    for row in rows:
        bma_end = bma_start + row.tenor
        index_end = index_start + row.tenor
        bma_schedule = _schedule(
            bma_start,
            bma_end,
            row.bma_period,
            bma_calendar,
            bma_schedule_convention,
        )
        index_schedule = _schedule(
            index_start,
            index_end,
            index_payment_period,
            index_calendar,
            index.businessDayConvention(),
        )
        swap = ql.BMASwap(
            ql.Swap.Payer,
            1.0,
            index_schedule,
            row.ratio,
            0.0,
            forecast_index,
            forecast_index.dayCounter(),
            bma_schedule,
            bma_index,
            bma_index.dayCounter(),
        )
        swap.setPricingEngine(ql.DiscountingSwapEngine(discount_handle))
        pillar = _last_relevant_date(
            swap,
            bma_index=bma_base,
            bma_calendar=bma_calendar,
            index=forecast_index,
        )
        if pillar <= asof:
            raise ValueError(f"BMA quote {row.quote_key} resolves before the as-of date")
        instruments.append((pillar, row, swap))

    instruments.sort(key=lambda item: (item[0], item[1].quote_key))
    pillar_dates = tuple(item[0] for item in instruments)
    if len(set(pillar_dates)) != len(pillar_dates):
        raise ValueError("BMA ratio quotes resolve to duplicate curve pillars")

    dates = [asof]
    discounts = [1.0]
    for pillar_date, row, swap in instruments:
        def objective(discount: float) -> float:
            if not math.isfinite(discount) or discount <= 0:
                raise ValueError("BMA curve discount factors must be positive and finite")
            trial = ql.DiscountCurve(
                dates + [pillar_date], discounts + [discount], ql.Actual365Fixed()
            )
            bma_curve_handle.linkTo(trial)
            swap.deepUpdate()
            return float(swap.fairLiborFraction()) - row.ratio

        solver = ql.Brent()
        solver.setMaxEvaluations(100)
        try:
            solved = float(solver.solve(objective, 1e-12, 0.95, 1e-6, 10.0))
        except RuntimeError as exc:
            raise ValueError(f"BMA ratio quote {row.quote_key} could not be bootstrapped") from exc
        if not math.isfinite(solved) or solved <= 0:
            raise ValueError(f"BMA ratio quote {row.quote_key} produced an invalid discount factor")
        dates.append(pillar_date)
        discounts.append(solved)

    curve = ql.DiscountCurve(dates, discounts, ql.Actual365Fixed())
    bma_curve_handle.linkTo(curve)
    pillars: list[BmaRatioPillar] = []
    for pillar_date, row, swap in instruments:
        swap.deepUpdate()
        implied = float(swap.fairLiborFraction())
        residual = implied - row.ratio
        if not math.isfinite(implied) or not math.isfinite(residual) or abs(residual) > residual_limit:
            raise ValueError(f"BMA ratio quote {row.quote_key} failed independent repricing")
        pillars.append(
            BmaRatioPillar(
                row.quote_key,
                row.ratio,
                date(pillar_date.year(), pillar_date.month(), pillar_date.dayOfMonth()),
                implied,
                residual,
            )
        )
    return curve, tuple(pillars)


__all__ = ["BmaRatioQuote", "BmaRatioPillar", "bootstrap_bma_ratio_curve"]
