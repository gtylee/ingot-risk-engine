"""Resolve source tenor-basis curve helper segments."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from ingot.adapters.ore_index_inputs import resolve_configured_index
from ingot.adapters.ore_term_curve_inputs import _tenor_basis_convention
from ingot.adapters.ore_helper_policy import helper_policy_fields
from ingot.errors import UnsupportedInputError
from ingot.market_types import CurveHelperSegmentSpec, CurveQuoteSpec, IndexOverrideSpec, ResolvedTenorBasisConventionSpec


def resolve_tenor_basis_segment(
    segment: ET.Element, convention_id: str, currency: str, conventions: ET.Element,
    quote_specs: list[CurveQuoteSpec], index_overrides: dict[str, IndexOverrideSpec],
) -> CurveHelperSegmentSpec:
    """Resolve tenor-basis indices, leg tenors and source helper policy."""
    terms = _tenor_basis_convention(conventions, convention_id)
    try:
        pay_resolved, pay_override = resolve_configured_index(conventions, terms.pay_index)
        receive_resolved, receive_override = resolve_configured_index(conventions, terms.receive_index)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported tenor basis index in convention {convention_id!r}: {exc}") from exc
    if (pay_resolved.currency != currency or receive_resolved.currency != currency
            or pay_resolved.overnight != receive_resolved.overnight):
        raise UnsupportedInputError(
            f"tenor basis indices in {convention_id!r} must share the selected currency "
            "and both be term or both overnight")
    if pay_override is not None:
        index_overrides[pay_resolved.name] = pay_override
    if receive_override is not None:
        index_overrides[receive_resolved.name] = receive_override
    pay_tenor = pay_resolved.tenor or "1D"
    receive_tenor = receive_resolved.tenor or "1D"
    for quote in quote_specs:
        if quote.basis_leg_tenors not in {
            (receive_tenor, pay_tenor), (pay_tenor, receive_tenor),
        }:
            raise UnsupportedInputError(
                f"basis quote {quote.quote_id!r} leg tenors disagree "
                "with its selected pay/receive convention")
    resolved_terms = ResolvedTenorBasisConventionSpec(
        terms.identifier, pay_resolved.name, receive_resolved.name, terms.pay_frequency,
        terms.receive_frequency, terms.spread_on_receive, terms.include_spread,
        terms.subperiod_coupon_type)
    return CurveHelperSegmentSpec(
        "Tenor Basis Swap", convention_id,
        tuple(item.quote_id for item in quote_specs), segment_tag=segment.tag,
        tenor_basis=resolved_terms,
        projection_curve_pay=(segment.findtext("./ProjectionCurvePay") or "").strip() or None,
        projection_curve_receive=(segment.findtext("./ProjectionCurveReceive") or "").strip() or None,
        **helper_policy_fields(segment))
