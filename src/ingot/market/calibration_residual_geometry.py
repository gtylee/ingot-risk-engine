"""Serial resolution of the exact native QL helper schedule residuals."""
from __future__ import annotations

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.conventions.daycounts import day_counter
from ingot.market.native_recipe_types import DepositQuote, SwapRateQuote
from ingot.market.native_recipes import native_curve_helpers
from ingot.numerical.calibration_residuals import DepositResidual, FixedAnnuityRow, FloatParRow, SwapParResidual
from ingot.risk_factors.native_keys import native_quote_factor


def _fixed_row(coupon, discount):
    pay, start, end = (d.to_date() for d in (coupon.date(), coupon.accrualStartDate(), coupon.accrualEndDate()))
    return FixedAnnuityRow(pay, start, end, float(coupon.nominal()), float(coupon.accrualPeriod()), discount.point(pay))


def _swap_row(key, pillar, helper, recipe, quote, geometry, asof):
    projection = geometry[recipe.curve_id]
    discount = geometry[recipe.discount_curve_id or recipe.curve_id]
    swap = helper.swap()
    index = swap.iborIndex()
    fixed, floating = [], []
    for flow in swap.fixedLeg():
        coupon = ql.as_coupon(flow)
        if coupon is None or coupon.date().to_date() <= asof:
            raise ValueError("unsupported non-live fixed helper cashflow")
        fixed.append(_fixed_row(coupon, discount))
    for flow in swap.floatingLeg():
        coupon = ql.as_floating_rate_coupon(flow)
        if (coupon is None or coupon.gearing() != 1.0 or coupon.spread() != 0.0
                or coupon.isInArrears() or coupon.fixingDate().to_date() < asof
                or coupon.date().to_date() <= asof or coupon.index().name() != index.name()):
            raise ValueError("unsupported helper floating coupon: only live unit-geared zero-spread IBOR")
        value, maturity, accrual = ql_ibor_coupon_projection_period(
            index, coupon.fixingDate(), coupon.accrualEndDate(), fixing_days=coupon.fixingDays(),
            at_par=recipe.use_at_par_coupons)
        value, maturity = value.to_date(), maturity.to_date()
        floating.append(FloatParRow(_fixed_row(coupon, discount), coupon.fixingDate().to_date(),
                                    value, maturity, accrual, projection.point(value), projection.point(maturity)))
    return SwapParResidual(key, pillar, discount.curve_id, quote.index_name, recipe.use_at_par_coupons,
                           tuple(fixed), tuple(floating))


def resolve_residual_geometry(raw, built, evidence, geometry):
    """Derive every row from the actual source helper, never caller-supplied rows."""
    specs = {curve.curve_id: curve for curve in raw.curves}
    rows = []
    for entry in evidence:
        recipe = specs[entry.curve_id]
        raw_quotes = {q.quote_id: q for q in recipe.quotes}
        with native_curve_helpers(raw.asof, recipe, discount_curve=built.get(recipe.discount_curve_id)) as (helpers, dependency):
            if dependency != entry.dependency_identity:
                raise ValueError("resolved helper dependency differs from QL primal calibration")
            if len(helpers) != len(entry.pillars):
                raise ValueError("resolved helper count differs from QL primal calibration")
            for (quote_id, target, helper, scale), expected in zip(helpers, entry.pillars, strict=True):
                pillar = helper.latestDate().to_date()
                if (quote_id, target, pillar, scale) != (expected.quote_key, expected.quote, expected.maturity, 1.0):
                    raise ValueError("resolved helper identity differs from QL primal calibration")
                quote = raw_quotes[quote_id]
                key = native_quote_factor(recipe.curve_id, quote_id)
                if isinstance(quote, DepositQuote) and isinstance(helper, ql.DepositRateHelper):
                    start, end = helper.earliestDate(), helper.maturityDate()
                    accrue = float(day_counter(quote.day_count).yearFraction(start, end))
                    curve = geometry[recipe.curve_id]
                    rows.append(DepositResidual(key, pillar, start.to_date(), end.to_date(), accrue,
                                                curve.point(start.to_date()), curve.point(end.to_date())))
                elif isinstance(quote, SwapRateQuote) and isinstance(helper, ql.SwapRateHelper):
                    rows.append(_swap_row(key, pillar, helper, recipe, quote, geometry, raw.asof))
                else:
                    raise ValueError("unsupported calibration residual helper type")
    return tuple(rows)
