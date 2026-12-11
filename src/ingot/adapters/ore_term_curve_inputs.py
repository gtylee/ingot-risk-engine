"""Resolve ordinary term swap and tenor-basis conventions."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from ingot.adapters.ore_curve_conventions import (
    _source_bool, _source_convention, _source_optional, _source_required,
)
from ingot.conventions.indices import resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedSwapConventionSpec, ResolvedTenorBasisConventionSpec


def _swap_convention(root: ET.Element, identifier: str) -> ResolvedSwapConventionSpec:
    node = _source_convention(root, "Swap", identifier)
    frequency = _source_optional(node, "FloatFrequency", identifier)
    coupon_type = _source_optional(node, "SubPeriodsCouponType", identifier)
    if frequency is not None and coupon_type not in {"Averaging", "Compounding"}:
        raise UnsupportedInputError("configured FloatFrequency requires explicit native SubPeriodsCouponType")
    return ResolvedSwapConventionSpec(
        identifier=identifier,
        index_name=_source_required(node, "Index", identifier),
        fixed_calendar=_source_optional(node, "FixedCalendar", identifier),
        fixed_frequency=_source_required(node, "FixedFrequency", identifier),
        fixed_convention=_source_optional(node, "FixedConvention", identifier),
        fixed_day_counter=_source_required(node, "FixedDayCounter", identifier),
        float_frequency=frequency, subperiod_coupon_type=coupon_type or "Compounding",
    )


def _tenor_basis_convention(
    root: ET.Element, identifier: str,
) -> ResolvedTenorBasisConventionSpec:
    node = _source_convention(root, "TenorBasisSwap", identifier)
    pay = _source_required(node, "PayIndex", identifier)
    receive = _source_required(node, "ReceiveIndex", identifier)
    receive_terms = resolve_index(receive)
    pay_terms = resolve_index(pay)
    pay_default = "1Y" if pay_terms.overnight else pay_terms.tenor
    pay_frequency = (node.findtext("PayFrequency") or "").strip() or pay_default
    if not pay_terms.overnight and pay_frequency != pay_default:
        raise UnsupportedInputError("nonstandard tenor basis PayFrequency is outside the resolved recipe")
    # Native TenorBasisSwapConvention::build defaults flags and frequency
    # when omitted; the convention, not the quote label, determines the legs.
    frequency = (node.findtext("ReceiveFrequency") or "").strip() or (
        "1Y" if receive_terms.overnight else receive_terms.tenor)
    return ResolvedTenorBasisConventionSpec(
        identifier=identifier, pay_index=pay, receive_index=receive,
        pay_frequency=pay_frequency, receive_frequency=frequency,
        spread_on_receive=(_source_bool(node, "SpreadOnRec", True, identifier)
                           if (node.findtext("SpreadOnRec") or "").strip() else True),
        include_spread=(_source_bool(node, "IncludeSpread", False, identifier)
                        if (node.findtext("IncludeSpread") or "").strip() else False),
        subperiod_coupon_type=(node.findtext("SubPeriodsCouponType") or "").strip() or "Compounding")
