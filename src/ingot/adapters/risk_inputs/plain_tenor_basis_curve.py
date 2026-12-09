"""Source-bound ordinary Ibor/Ibor tenor-basis helper-curve recipe."""
from __future__ import annotations

from datetime import date
from typing import Mapping

import QuantLib as ql

from ingot.conventions.indices import make_index, resolve_index
from ingot.market.ql_conventions import _bday, _date, _day_counter, _period, _source_calendar
from ingot.market_builders.helper_curve import HelperPillar, bootstrap_helper_curve
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.market_builders.helper_pillars import select_typed_helper_rows
from ingot.market_builders.helper_curve_cashflows import _deposit_index
from ingot.market_types import SelectedCurveSpec
from ingot.sensitivity.types import UnsupportedSensitivityError


def is_plain_tenor_basis(spec: SelectedCurveSpec) -> bool:
    terms = next((segment.tenor_basis for segment in spec.helper_segments
                  if segment.segment_type == "Tenor Basis Swap"), None)
    if terms is None:
        return False
    receive = resolve_index(terms.receive_index)
    return not receive.overnight and _period(terms.receive_frequency) == _period(receive.tenor)


def build_plain_tenor_basis_curve(
    asof: date, spec: SelectedCurveSpec, quotes: Mapping[str,float],
    dependencies: Mapping[str, ql.YieldTermStructure],
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Bootstrap native term-frequency legs, including a receiving-side unknown.

    More complex compounded/subperiod frequencies continue through their
    separate numerical recipe. Blank projection role means the curve being
    built, per ORE YieldCurve::addTenorBasisSwaps.
    """
    basis = [segment for segment in spec.helper_segments if segment.segment_type == "Tenor Basis Swap"]
    if (len(basis) != 1 or any(segment.segment_type not in {"Deposit", "Tenor Basis Swap"}
            for segment in spec.helper_segments) or spec.interpolation_variable.casefold() != "discount"
            or spec.interpolation_method.casefold() != "loglinear"
            or spec.extrapolation_method != "ContinuousForward"):
        raise UnsupportedSensitivityError("plain tenor basis requires deposit then native term basis")
    segment = basis[0]
    terms = segment.tenor_basis
    if (not is_plain_tenor_basis(spec) or terms.include_spread
            or terms.subperiod_coupon_type.casefold() != "compounding"):
        raise UnsupportedSensitivityError("plain tenor basis convention is unsupported")
    pay_id = segment.projection_curve_pay or spec.curve_id
    rec_id = segment.projection_curve_receive or spec.curve_id
    if (pay_id == spec.curve_id) == (rec_id == spec.curve_id):
        raise UnsupportedSensitivityError("plain basis needs exactly one unknown projection curve")
    known_projection = pay_id if rec_id == spec.curve_id else rec_id
    if (not spec.discount_curve_id or spec.discount_curve_id == spec.curve_id
            or set(dependencies) != {spec.discount_curve_id, known_projection}):
        raise UnsupportedSensitivityError("plain basis selected curve roles disagree")
    definitions = {quote.quote_id: quote for quote in spec.quote_specs}
    rows = []
    with source_curve_ql_state(asof, at_par_coupons=spec.at_par_coupons):

        def index(name: str, curve_id: str) -> ql.IborIndex:
            convention = resolve_index(name)
            if convention.currency != spec.currency or convention.overnight:
                raise UnsupportedSensitivityError("plain tenor basis requires matching term indices")
            handle = (ql.YieldTermStructureHandle(dependencies[curve_id])
                      if curve_id != spec.curve_id else ql.YieldTermStructureHandle())
            return make_index(name, forwarding_curve=handle, override=spec.index_overrides.get(name))

        pay = index(terms.pay_index, pay_id)
        rec = index(terms.receive_index, rec_id)
        spread, other = (rec, pay) if terms.spread_on_receive else (pay, rec)
        spread_unknown = (rec_id if terms.spread_on_receive else pay_id) == spec.curve_id
        discount = ql.YieldTermStructureHandle(dependencies[spec.discount_curve_id])
        for seg in spec.helper_segments:
            for key in seg.quote_ids:
                item = definitions[key]
                if key not in quotes:
                    if item.optional:
                        continue
                    raise UnsupportedSensitivityError(f"missing plain basis source quote {key}")
                value = quotes[key]
                quote = ql.QuoteHandle(ql.SimpleQuote(value))
                period = _period(item.tenor)
                if seg.segment_type == "Deposit":
                    d = seg.deposit
                    if d.index_based:
                        idx = _deposit_index(d.index_name, item.tenor, spec)
                        cal, roll, eom, dc = (idx.fixingCalendar(), idx.businessDayConvention(),
                                              idx.endOfMonth(), idx.dayCounter())
                    else:
                        cal, roll, eom, dc = (_source_calendar(d.calendar), _bday(d.business_day_convention),
                                              d.end_of_month, _day_counter(d.day_counter))
                    helper = ql.DepositRateHelper(quote, period, item.forward_start_days, cal, roll, eom, dc)
                else:
                    helper = ql.IborIborBasisSwapRateHelper(
                        quote, period, pay.fixingDays(), pay.fixingCalendar(), pay.businessDayConvention(),
                        pay.endOfMonth(), spread, other, discount, spread_unknown,
                        not spec.at_par_coupons)
                    if (seg.pillar_choice == "MaturityDate"
                            and helper.pillarDate() != helper.maturityDate()):
                        raise UnsupportedSensitivityError("QL tenor basis helper cannot select MaturityDate pillar")
                rows.append((key, value, helper, 1.))
        rows = select_typed_helper_rows(spec.helper_segments, rows)
        return bootstrap_helper_curve(spec.curve_id, rows, asof=_date(asof),
            day_counter=_day_counter(spec.day_counter), extrapolate=spec.extrapolate)
