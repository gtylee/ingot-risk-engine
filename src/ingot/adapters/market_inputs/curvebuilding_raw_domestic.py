"""Domestic GBP, CHF, and JPY QuantLib helper recipes for CurveBuilding."""
from __future__ import annotations

from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawError,
    RawRateHelperEntry,
    _CURVE_RECIPES,
    _period,
)

def _deposit(quote: float, tenor: str, index: ql.IborIndex, start_days: int) -> ql.RateHelper:
    period = _period(tenor)
    return ql.DepositRateHelper(
        quote, period, start_days, index.fixingCalendar(), index.businessDayConvention(),
        index.endOfMonth(), index.dayCounter(),
    )

def _domestic_helpers(
    curve_id: str,
    quote_values: Mapping[str, float],
    discount: ql.YieldTermStructure | None,
    projection: ql.YieldTermStructure | None = None,
) -> list[RawRateHelperEntry]:
    entries: list[RawRateHelperEntry] = []
    if curve_id == "GBP1D":
        index = ql.Sonia()
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.OISRateHelper(
                0, _period(tenor), quote, index,
                paymentLag=0, paymentConvention=ql.Following,
                paymentFrequency=ql.Annual, paymentCalendar=index.fixingCalendar(),
                lockoutDays=0, rule=ql.DateGeneration.Backward,
                convention=ql.Following, fixedDayCount=ql.Actual365Fixed(),
            )
            entries.append((key, quote, helper))
    elif curve_id == "GBP3M":
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            index = ql.GBPLibor(_period(tenor))
            quote = quote_values[key]
            entries.append((key, quote, _deposit(quote, tenor, index, 0), index))
        if "BASIS_SWAP/BASIS_SPREAD/6M/3M/GBP/1Y" in quote_values:
            base_index = ql.GBPLibor(ql.Period(3, ql.Months))
            if discount is None or projection is None:
                raise CurveBuildingRawError("GBP3M tenor basis requires GBP1D discount and GBP6M projection curves")
            pay_index = ql.GBPLibor(ql.Period(6, ql.Months)).clone(ql.YieldTermStructureHandle(projection))
            schedule_calendar = pay_index.fixingCalendar()
            basis_keys = _CURVE_RECIPES[curve_id][1][2]
            for key in basis_keys:
                quote = quote_values[key]
                helper = ql.IborIborBasisSwapRateHelper(
                    ql.QuoteHandle(ql.SimpleQuote(quote)),
                    _period(key.rsplit("/", 1)[1]),
                    0,
                    schedule_calendar,
                    ql.ModifiedFollowing,
                    False,
                    base_index,
                    pay_index,
                    ql.YieldTermStructureHandle(discount),
                    True,
                    rule=ql.DateGeneration.Backward,
                )
                entries.append((key, quote, helper))
    elif curve_id == "GBP6M":
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            index = ql.GBPLibor(_period(tenor))
            quote = quote_values[key]
            entries.append((key, quote, _deposit(quote, tenor, index, 0), index))
        index = ql.GBPLibor(ql.Period(6, ql.Months))
        for key in _CURVE_RECIPES[curve_id][1][2]:
            start = key.split("/")[-2]
            months = int(start[:-1]) * (12 if start.endswith("Y") else 1)
            quote = quote_values[key]
            entries.append((key, quote, ql.FraRateHelper(quote, months, index), index))
        for key in _CURVE_RECIPES[curve_id][2][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.SwapRateHelper(
                quote, _period(tenor), ql.UnitedKingdom(), ql.Semiannual,
                ql.ModifiedFollowing, ql.Actual365Fixed(), index, ql.QuoteHandle(),
                ql.Period(0, ql.Days), ql.YieldTermStructureHandle(discount),
            )
            entries.append((key, quote, helper))
    elif curve_id == "CHF1D":
        calendar = ql.Switzerland()
        index = ql.OvernightIndex("CHF-TOIS", 1, ql.CHFCurrency(), calendar, ql.Actual360())
        key = _CURVE_RECIPES[curve_id][0][2][0]
        quote = quote_values[key]
        entries.append((key, quote, ql.DepositRateHelper(quote, ql.Period(1, ql.Days), 0, calendar, ql.Following, False, ql.Actual360())))
        for key in _CURVE_RECIPES[curve_id][1][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.OISRateHelper(
                1, _period(tenor), quote, index,
                paymentLag=2, paymentConvention=ql.Following,
                paymentFrequency=ql.Annual, paymentCalendar=calendar,
                lockoutDays=0, rule=ql.DateGeneration.Backward,
                convention=ql.Following, fixedDayCount=ql.Thirty360(ql.Thirty360.BondBasis),
            )
            entries.append((key, quote, helper))
    elif curve_id in {"CHF3M", "CHF6M"}:
        tenor_months = 3 if curve_id == "CHF3M" else 6
        index = ql.CHFLibor(ql.Period(tenor_months, ql.Months))
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            entries.append((key, quote, _deposit(quote, tenor, ql.CHFLibor(_period(tenor)), 2)))
        if curve_id == "CHF6M":
            for key in _CURVE_RECIPES[curve_id][1][2]:
                start = key.split("/")[-2]
                months = int(start[:-1])
                quote = quote_values[key]
                entries.append((key, quote, ql.FraRateHelper(quote, months, index)))
        fixed_calendar = ql.JointCalendar(ql.Switzerland(), ql.UnitedKingdom(), ql.JoinHolidays)
        for key in _CURVE_RECIPES[curve_id][2][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.SwapRateHelper(
                quote, _period(tenor), fixed_calendar, ql.Annual,
                ql.ModifiedFollowing, ql.Thirty360(ql.Thirty360.BondBasis),
                index, ql.QuoteHandle(), ql.Period(0, ql.Days),
                ql.YieldTermStructureHandle(discount),
            )
            entries.append((key, quote, helper))
    elif curve_id == "JPY1D":
        index = ql.Tonar()
        calendar = index.fixingCalendar()
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.OISRateHelper(
                2, _period(tenor), quote, index,
                paymentLag=1, paymentConvention=ql.Following,
                paymentFrequency=ql.Annual, paymentCalendar=calendar,
                lockoutDays=0, rule=ql.DateGeneration.Backward,
                convention=ql.Following, fixedDayCount=ql.Actual360(),
            )
            entries.append((key, quote, helper))
    elif curve_id == "JPY6M":
        index = ql.JPYLibor(ql.Period(6, ql.Months))
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            entries.append((key, quote, _deposit(quote, tenor, ql.JPYLibor(_period(tenor)), 2)))
        fixed_calendar = ql.JointCalendar(ql.Japan(), ql.UnitedKingdom(), ql.JoinHolidays)
        for key in _CURVE_RECIPES[curve_id][1][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.SwapRateHelper(
                quote, _period(tenor), fixed_calendar, ql.Semiannual,
                ql.ModifiedFollowing, ql.Actual365Fixed(), index,
                ql.QuoteHandle(), ql.Period(0, ql.Days),
                ql.YieldTermStructureHandle(discount),
            )
            entries.append((key, quote, helper))
    else:
        raise CurveBuildingRawError(f"unsupported raw domestic curve {curve_id}")
    return entries
