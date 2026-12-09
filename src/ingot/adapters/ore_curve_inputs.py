"""Resolve selected ORE curve recipes and index conventions into typed inputs."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from types import SimpleNamespace

from ingot.adapters.ore_index_inputs import (index_override, resolved_index_id,
                                             validate_term_index)
from ingot.adapters.ore_curve_quotes import resolve_quote_key_fields
from ingot.adapters.ore_curve_conventions import _source_bool, _source_convention, _source_required
from ingot.adapters.ore_term_curve_inputs import _swap_convention, _tenor_basis_convention
from ingot.adapters.ore_helper_policy import helper_policy_fields
from ingot.adapters.ore_future_inputs import decode_future_quote_key, resolve_future_convention
from ingot.adapters.ore_market_fixings import read_selected_fixings
from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import resolve_index
from ingot.domain import RunRequest
from ingot.market_types import (CurveHelperSegmentSpec, CurveQuoteSpec,
                                IndexOverrideSpec, ResolvedDepositConventionSpec,
                                ResolvedFraConventionSpec, ResolvedOisConventionSpec,
                                ResolvedSwapConventionSpec,
                                ResolvedTenorBasisConventionSpec,
                                SelectedCurveSpec, ZeroRateConventionSpec)


def _deposit_convention(root: ET.Element, identifier: str) -> ResolvedDepositConventionSpec:
    node = _source_convention(root, "Deposit", identifier)
    raw = _source_required(node, "IndexBased", identifier).lower()
    if raw in {"true", "yes", "1"}:
        return ResolvedDepositConventionSpec(
            identifier, True, index_name=_source_required(node, "Index", identifier))
    if raw not in {"false", "no", "0"}:
        raise UnsupportedInputError(f"invalid IndexBased value {raw!r} in {identifier!r}")
    _source_required(node, "EOM", identifier)
    eom = _source_bool(node, "EOM", False, f"deposit convention {identifier}")
    settlement_days_text = _source_required(node, "SettlementDays", identifier)
    try:
        settlement_days = int(settlement_days_text)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"invalid SettlementDays in deposit convention {identifier!r}") from exc
    if settlement_days < 0:
        raise UnsupportedInputError(
            f"invalid SettlementDays in deposit convention {identifier!r}")
    return ResolvedDepositConventionSpec(
        identifier, False,
        calendar=_source_required(node, "Calendar", identifier),
        business_day_convention=_source_required(node, "Convention", identifier),
        end_of_month=eom,
        day_counter=_source_required(node, "DayCounter", identifier),
        settlement_days=settlement_days)


def _ois_convention(root: ET.Element, identifier: str) -> ResolvedOisConventionSpec:
    node = _source_convention(root, "OIS", identifier)
    spot_lag_text = _source_required(node, "SpotLag", identifier)
    _source_required(node, "EOM", identifier)
    payment_lag_text = (node.findtext("./PaymentLag") or "0").strip()
    try:
        spot_lag = int(spot_lag_text)
        payment_lag = int(payment_lag_text)
    except ValueError as exc:
        raise UnsupportedInputError(f"invalid OIS lag in convention {identifier!r}") from exc
    if spot_lag < 0 or payment_lag < 0:
        raise UnsupportedInputError(f"invalid OIS lag in convention {identifier!r}")
    return ResolvedOisConventionSpec(
        identifier=identifier,
        index_name=_source_required(node, "Index", identifier),
        spot_lag=spot_lag,
        payment_lag=payment_lag,
        payment_frequency=(node.findtext("./FixedFrequency") or "Annual").strip(),
        payment_convention=(node.findtext("./FixedPaymentConvention") or "Following").strip(),
        fixed_convention=(node.findtext("./FixedConvention") or "Following").strip(),
        fixed_day_counter=_source_required(node, "FixedDayCounter", identifier),
        fixed_calendar=(node.findtext("./FixedCalendar") or "").strip() or None,
        payment_calendar=(node.findtext("./PaymentCalendar") or "").strip() or None,
        rule=(node.findtext("./Rule") or "Backward").strip(),
        end_of_month=_source_bool(node, "EOM", False, f"OIS convention {identifier}"))


def _fra_convention(root: ET.Element, identifier: str) -> ResolvedFraConventionSpec:
    node = _source_convention(root, "FRA", identifier)
    return ResolvedFraConventionSpec(
        identifier, _source_required(node, "Index", identifier))


def _zero_convention(root: ET.Element, identifier: str) -> ZeroRateConventionSpec:
    matches = [node for node in root.findall("./Zero")
               if (node.findtext("./Id") or "").strip() == identifier]
    if len(matches) != 1:
        raise UnsupportedInputError(f"zero convention reference {identifier!r} is missing or duplicated")
    node = matches[0]
    if not _source_bool(node, "TenorBased", False, f"zero convention {identifier}"):
        raise UnsupportedInputError("only tenor-based direct zero quotes are supported")
    day_counter_name = (node.findtext("./DayCounter") or "").strip()
    tenor_calendar = (node.findtext("./TenorCalendar") or "").strip()
    if not day_counter_name or not tenor_calendar:
        raise UnsupportedInputError(f"zero convention {identifier!r} lacks required tenor fields")
    spot_lag_text = (node.findtext("./SpotLag") or "0").strip()
    try:
        spot_lag = int(spot_lag_text)
    except ValueError as exc:
        raise UnsupportedInputError(f"zero convention {identifier!r} has invalid SpotLag") from exc
    if spot_lag < 0:
        raise UnsupportedInputError(f"zero convention {identifier!r} has invalid SpotLag")
    return ZeroRateConventionSpec(
        identifier, day_counter_name,
        (node.findtext("./Compounding") or "Continuous").strip(),
        (node.findtext("./CompoundingFrequency") or "Annual").strip(),
        tenor_calendar, spot_lag,
        (node.findtext("./SpotCalendar") or "").strip() or None,
        (node.findtext("./RollConvention") or "Following").strip(),
        _source_bool(node, "EOM", False, f"zero convention {identifier}"))


def resolve_curve_specs(request: RunRequest, selected_curve_ids: set[str]) -> dict[str, SelectedCurveSpec]:
    config = ET.parse(request.curve_config_file).getroot()
    conventions = ET.parse(request.conventions_file).getroot()
    selected: dict[str, SelectedCurveSpec] = {}
    fixing_source = None
    for node in config.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("./CurveId") or "").strip()
        if curve_id not in selected_curve_ids:
            continue
        if curve_id in selected:
            raise UnsupportedInputError(f"duplicate selected curve definition {curve_id!r}")
        currency = (node.findtext("./Currency") or "").strip().upper()
        if len(currency) != 3 or not currency.isalpha():
            raise UnsupportedInputError(f"selected curve {curve_id!r} has invalid currency")
        segments = node.findall("./Segments/*")
        if not segments:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has no curve segments")
        quote_specs: list[CurveQuoteSpec] = []
        helper_segments: list[CurveHelperSegmentSpec] = []
        index_overrides: dict[str, IndexOverrideSpec] = {}
        zero_convention = None
        for segment in segments:
            segment_type = (segment.findtext("./Type") or "").strip()
            convention_id = (segment.findtext("./Conventions") or "").strip()
            if not segment_type or not convention_id:
                raise UnsupportedInputError(
                    f"selected curve {curve_id!r} segment needs explicit type and convention reference")
            segment_quote_specs: list[CurveQuoteSpec] = []
            for quote_node in segment.findall("./Quotes/Quote"):
                quote_id = (quote_node.text or "").strip()
                if not quote_id:
                    raise UnsupportedInputError(f"selected curve {curve_id!r} has an empty quote identifier")
                optional_text = quote_node.get("optional", "false").strip().lower()
                if optional_text not in {"true", "false"}:
                    raise UnsupportedInputError(f"selected quote {quote_id!r} has invalid optional flag")
                (tenor, forward_start, quote_day_counter, forward_start_tenor,
                 settlement_days, index_tenor, basis_leg_tenors) = resolve_quote_key_fields(
                    quote_id, segment_type, curve_id, currency)
                resolved_quote = CurveQuoteSpec(
                    quote_id, tenor, optional_text == "true", segment_type,
                    convention_id, forward_start, quote_day_counter,
                    forward_start_tenor, settlement_days, index_tenor,
                    basis_leg_tenors,
                    decode_future_quote_key(quote_id, currency) if segment_type == "Future" else None)
                quote_specs.append(resolved_quote)
                segment_quote_specs.append(resolved_quote)
            if not segment_quote_specs:
                # ORE curve files may retain a helper segment with only XML
                # comments while its market quotes are intentionally disabled.
                continue
            if segment_type == "Deposit":
                terms = _deposit_convention(conventions, convention_id)
                if terms.index_based:
                    index_name = terms.index_name
                    assert index_name is not None
                    for quote_spec in segment_quote_specs:
                        try:
                            overnight = resolve_index(index_name)
                        except ValueError:
                            overnight = None
                        if overnight is not None and overnight.overnight:
                            continue
                        identifier = resolved_index_id(index_name, quote_spec.tenor)
                        override = index_override(conventions, identifier.upper())
                        if override is not None:
                            index_overrides[identifier] = override
                helper_segments.append(CurveHelperSegmentSpec(
                    segment_type, convention_id,
                    tuple(item.quote_id for item in segment_quote_specs),
                    segment_tag=segment.tag, deposit=terms,
                    projection_curve=(segment.findtext("./ProjectionCurve") or "").strip() or None,
                    **helper_policy_fields(segment)))
            elif segment_type == "OIS":
                terms = _ois_convention(conventions, convention_id)
                index_name = terms.index_name
                try:
                    index_id = resolve_index(index_name).name
                except ValueError as exc:
                    raise UnsupportedInputError(
                        f"unsupported OIS index {index_name!r} in {convention_id!r}: {exc}") from exc
                override = index_override(conventions, index_id)
                if override is not None:
                    index_overrides[index_id] = override
                helper_segments.append(CurveHelperSegmentSpec(
                    segment_type, convention_id,
                    tuple(item.quote_id for item in segment_quote_specs),
                    segment_tag=segment.tag, ois=terms,
                    projection_curve=(segment.findtext("./ProjectionCurve") or "").strip() or None,
                    **helper_policy_fields(segment)))
            elif segment_type == "Future" and segment.tag == "Simple":
                terms = resolve_future_convention(conventions, convention_id, currency)
                index = resolve_index(terms.index_name)
                override = index_override(conventions, index.name)
                if override is not None:
                    index_overrides[index.name] = override
                if any(item.future is None or item.future.overnight != index.overnight
                       or (not index.overnight and item.tenor != index.tenor)
                       for item in segment_quote_specs):
                    raise UnsupportedInputError("future quote instrument/tenor differs from selected index")
                helper_segments.append(CurveHelperSegmentSpec(
                    segment_type, convention_id, tuple(item.quote_id for item in segment_quote_specs),
                    segment_tag=segment.tag, future=terms,
                    projection_curve=(segment.findtext("./ProjectionCurve") or "").strip() or None,
                    **helper_policy_fields(segment)))
            elif segment_type == "FRA" and segment.tag == "Simple":
                terms = _fra_convention(conventions, convention_id)
                index_name = validate_term_index(
                    terms.index_name, currency, convention_id, conventions, index_overrides)
                terms = ResolvedFraConventionSpec(convention_id, index_name)
                for quote_spec in segment_quote_specs:
                    if quote_spec.index_tenor != resolve_index(index_name).tenor:
                        raise UnsupportedInputError(
                            f"FRA quote {quote_spec.quote_id!r} index tenor differs from its convention")
                helper_segments.append(CurveHelperSegmentSpec(
                    segment_type, convention_id,
                    tuple(item.quote_id for item in segment_quote_specs),
                    segment_tag=segment.tag, fra=terms,
                    projection_curve=(segment.findtext("./ProjectionCurve") or "").strip() or None,
                    **helper_policy_fields(segment)))
            elif segment_type == "Swap" and segment.tag == "Simple":
                terms = _swap_convention(conventions, convention_id)
                index_name = validate_term_index(
                    terms.index_name, currency, convention_id, conventions, index_overrides)
                terms = ResolvedSwapConventionSpec(
                    terms.identifier, index_name, terms.fixed_calendar,
                    terms.fixed_frequency, terms.fixed_convention,
                    terms.fixed_day_counter, terms.float_frequency, terms.subperiod_coupon_type)
                for quote_spec in segment_quote_specs:
                    if quote_spec.index_tenor != resolve_index(index_name).tenor:
                        raise UnsupportedInputError(
                            f"swap quote {quote_spec.quote_id!r} index tenor differs from its convention")
                helper_segments.append(CurveHelperSegmentSpec(
                    segment_type, convention_id,
                    tuple(item.quote_id for item in segment_quote_specs),
                    segment_tag=segment.tag, swap=terms,
                    projection_curve=(segment.findtext("./ProjectionCurve") or "").strip() or None,
                    **helper_policy_fields(segment)))
            elif segment_type == "Tenor Basis Swap" and segment.tag == "TenorBasis":
                terms = _tenor_basis_convention(conventions, convention_id)
                pay_index = validate_term_index(
                    terms.pay_index, currency, convention_id, conventions, index_overrides)
                receive_index = validate_term_index(
                    terms.receive_index, currency, convention_id, conventions, index_overrides)
                terms = ResolvedTenorBasisConventionSpec(
                    terms.identifier, pay_index, receive_index, terms.receive_frequency,
                    terms.spread_on_receive, terms.include_spread,
                    terms.subperiod_coupon_type)
                pay_tenor = resolve_index(pay_index).tenor
                receive_tenor = resolve_index(receive_index).tenor
                for quote_spec in segment_quote_specs:
                    if quote_spec.basis_leg_tenors not in {(receive_tenor, pay_tenor), (pay_tenor, receive_tenor)}:
                        raise UnsupportedInputError(
                            f"basis quote {quote_spec.quote_id!r} leg tenors disagree "
                            "with its selected pay/receive convention")
                helper_segments.append(CurveHelperSegmentSpec(
                    segment_type, convention_id,
                    tuple(item.quote_id for item in segment_quote_specs),
                    segment_tag=segment.tag, tenor_basis=terms,
                    projection_curve_pay=(segment.findtext("./ProjectionCurvePay") or "").strip() or None,
                    projection_curve_receive=(segment.findtext("./ProjectionCurveReceive") or "").strip() or None,
                    **helper_policy_fields(segment)))
            elif segment.tag == "Direct" and segment_type.lower() == "zero":
                if len(segments) != 1 or zero_convention is not None:
                    raise UnsupportedInputError("ORE direct zero curves require exactly one zero segment")
                zero_convention = _zero_convention(conventions, convention_id)
            else:
                raise UnsupportedInputError(
                    f"selected curve {curve_id!r} has unsupported segment {segment_type!r}")
        if not quote_specs:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has no supported quotes")
        # ORE YieldCurve treats an empty discount ID exactly like its own
        # curve ID (yieldcurve.cpp), i.e. self discounting for standard
        # single-curve swap helpers. Resolve that source semantics here;
        # an explicitly different projection is not silently re-bound.
        discount_id = (node.findtext("./DiscountCurve") or "").strip() or None
        swap_segments = tuple(segment for segment in helper_segments
                              if segment.segment_type == "Swap")
        if (discount_id is None and swap_segments
                and all(segment.projection_curve in {None, curve_id}
                        for segment in swap_segments)):
            discount_id = curve_id
        future_indices = {s.future.index_name for s in helper_segments if s.future is not None
                          and resolve_index(s.future.index_name).overnight}
        calibration_fixings = {}
        fixing_sha = None
        if future_indices:
            if fixing_source is None:
                fixing_source = read_selected_fixings(
                    SimpleNamespace(fixing_data_file=getattr(request, "fixing_data_file", None)))
            calibration_fixings = {key: value for key, value in fixing_source.fixings.items()
                                   if key[0] in future_indices}
            fixing_sha = fixing_source.source_sha256
        selected[curve_id] = SelectedCurveSpec(
            curve_id, currency,
            (node.findtext("./InterpolationVariable") or "Discount").strip(),
            (node.findtext("./InterpolationMethod") or "LogLinear").strip(),
            (node.findtext("./YieldCurveDayCounter") or "A365").strip(),
            _source_bool(node, "Extrapolation", True, f"curve {curve_id}"),
            (node.findtext("./ExtrapolationMethod") or "ContinuousForward").strip(),
            tuple(quote_specs), zero_convention, index_overrides,
            tuple(helper_segments), discount_id,
            getattr(request, "use_at_par_coupons_curves", True), calibration_fixings, fixing_sha)
    missing = selected_curve_ids - selected.keys()
    if missing:
        raise UnsupportedInputError(f"selected yield curve definition(s) missing: {sorted(missing)}")
    return selected


__all__ = ["resolve_curve_specs"]
