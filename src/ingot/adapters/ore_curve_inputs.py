"""Resolve selected ORE curve recipes and index conventions into typed inputs."""
from __future__ import annotations

import re
from typing import Mapping
import xml.etree.ElementTree as ET

from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import resolve_index
from ingot.domain import CapFloorTrade, RunRequest, Swap
from ingot.market_types import (CurveHelperSegmentSpec, CurveQuoteSpec,
                                IndexOverrideSpec, ResolvedDepositConventionSpec,
                                ResolvedOisConventionSpec, SelectedCurveSpec,
                                ZeroRateConventionSpec)


def _source_bool(node: ET.Element, name: str, default: bool, label: str) -> bool:
    value = node.findtext(f"./{name}")
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "yes", "1", "y"}:
        return True
    if normalized in {"false", "no", "0", "n"}:
        return False
    raise UnsupportedInputError(f"invalid {label} boolean {value!r}")


def _source_required(node: ET.Element, name: str, identifier: str) -> str:
    value = (node.findtext(f"./{name}") or "").strip()
    if not value:
        raise UnsupportedInputError(f"convention {identifier!r} requires explicit {name}")
    return value


def _source_convention(root: ET.Element, tag: str, identifier: str) -> ET.Element:
    matches = [node for node in root.findall(f"./{tag}")
               if (node.findtext("./Id") or "").strip() == identifier]
    if len(matches) != 1:
        raise UnsupportedInputError(
            f"selected {tag} convention {identifier!r} is missing or duplicated")
    return matches[0]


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


def _resolved_quote_fields(quote_id: str, segment_type: str,
                           curve_id: str) -> tuple[str, int | None, str | None]:
    parts = quote_id.split("/")
    if not parts or not parts[-1].strip():
        raise UnsupportedInputError(f"selected quote {quote_id!r} has no tenor")
    if segment_type.lower() == "zero":
        if (len(parts) != 6 or parts[0].upper() != "ZERO" or parts[1].upper() != "RATE"
                or parts[3] != curve_id):
            raise UnsupportedInputError(
                f"zero quote {quote_id!r} does not bind to selected curve {curve_id}")
        return parts[-1], None, parts[4]
    if segment_type == "Deposit":
        if len(parts) < 5:
            raise UnsupportedInputError(
                f"deposit quote {quote_id!r} must encode an explicit forward start")
        start_match = re.fullmatch(r"(\d+)D", parts[-2].strip().upper())
        if start_match is None:
            raise UnsupportedInputError(
                f"deposit quote {quote_id!r} must encode a day-based forward start")
        return parts[-1], int(start_match.group(1)), None
    return parts[-1], None, None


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


def _index_override(root: ET.Element, identifier: str) -> IndexOverrideSpec | None:
    matches = [node for node in root.findall("./IborIndex")
               if (node.findtext("./Id") or "").strip().upper() == identifier]
    if len(matches) > 1:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} is duplicated")
    if not matches:
        return None
    node = matches[0]
    day_counter = (node.findtext("./DayCounter") or "").strip()
    fixing_calendar = (node.findtext("./FixingCalendar") or "").strip()
    convention = (node.findtext("./BusinessDayConvention") or "").strip()
    settlement_text = (node.findtext("./SettlementDays") or "").strip()
    if not day_counter or not fixing_calendar or not convention or not settlement_text:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} lacks required source fields")
    try:
        settlement_days = int(settlement_text)
    except ValueError as exc:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} has invalid SettlementDays") from exc
    if settlement_days < 0:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} has invalid SettlementDays")
    eom_text = node.findtext("./EndOfMonth")
    if eom_text is None:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} lacks EndOfMonth")
    return IndexOverrideSpec(identifier, fixing_calendar, day_counter, settlement_days,
                             convention, _source_bool(node, "EndOfMonth", False,
                                                     f"IborIndex override {identifier}"))


def _resolved_index_id(name: str, tenor: str) -> str:
    try:
        return resolve_index(name, tenor=tenor).name
    except ValueError as exc:
        raise UnsupportedInputError(f"unsupported deposit index {name!r} for tenor {tenor!r}: {exc}") from exc


def _requested_index_ids(request: RunRequest, selected_forwards: Mapping[str, str]) -> set[str]:
    """Resolve selected and traded indexes independently of curve recipes."""
    names: list[tuple[str, str | None]] = [(name, None) for name in selected_forwards]
    for trade in request.portfolio:
        if isinstance(trade, Swap):
            names.extend((leg.index, leg.tenor) for leg in trade.legs
                         if leg.leg_type == "float" and leg.index)
        elif isinstance(trade, CapFloorTrade):
            names.append((trade.index, trade.index_period))
    result: set[str] = set()
    for name, tenor in names:
        try:
            result.add(resolve_index(name, tenor=tenor).name)
        except ValueError as exc:
            raise UnsupportedInputError(f"unsupported selected or traded index {name!r}: {exc}") from exc
    return result


def resolve_index_overrides(request: RunRequest,
                            selected_forwards: Mapping[str, str]) -> dict[str, IndexOverrideSpec]:
    conventions = ET.parse(request.conventions_file).getroot()
    result: dict[str, IndexOverrideSpec] = {}
    for index_id in sorted(_requested_index_ids(request, selected_forwards)):
        override = _index_override(conventions, index_id)
        if override is None:
            continue
        try:
            resolve_index(index_id, override=override)
        except ValueError as exc:
            raise UnsupportedInputError(
                f"unsupported IborIndex override for selected/traded index {index_id!r}: {exc}") from exc
        result[index_id] = override
    return result


def resolve_curve_specs(request: RunRequest, selected_curve_ids: set[str]) -> dict[str, SelectedCurveSpec]:
    config = ET.parse(request.curve_config_file).getroot()
    conventions = ET.parse(request.conventions_file).getroot()
    selected: dict[str, SelectedCurveSpec] = {}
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
                tenor, forward_start, quote_day_counter = _resolved_quote_fields(
                    quote_id, segment_type, curve_id)
                resolved_quote = CurveQuoteSpec(
                    quote_id, tenor, optional_text == "true", segment_type,
                    convention_id, forward_start, quote_day_counter)
                quote_specs.append(resolved_quote)
                segment_quote_specs.append(resolved_quote)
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
                        identifier = _resolved_index_id(index_name, quote_spec.tenor)
                        override = _index_override(conventions, identifier.upper())
                        if override is not None:
                            index_overrides[identifier] = override
                helper_segments.append(CurveHelperSegmentSpec(
                    segment_type, convention_id,
                    tuple(item.quote_id for item in segment_quote_specs), deposit=terms))
            elif segment_type == "OIS":
                terms = _ois_convention(conventions, convention_id)
                index_name = terms.index_name
                try:
                    index_id = resolve_index(index_name).name
                except ValueError as exc:
                    raise UnsupportedInputError(
                        f"unsupported OIS index {index_name!r} in {convention_id!r}: {exc}") from exc
                override = _index_override(conventions, index_id)
                if override is not None:
                    index_overrides[index_id] = override
                helper_segments.append(CurveHelperSegmentSpec(
                    segment_type, convention_id,
                    tuple(item.quote_id for item in segment_quote_specs), ois=terms))
            elif segment.tag == "Direct" and segment_type.lower() == "zero":
                if len(segments) != 1 or zero_convention is not None:
                    raise UnsupportedInputError("ORE direct zero curves require exactly one zero segment")
                zero_convention = _zero_convention(conventions, convention_id)
            else:
                raise UnsupportedInputError(
                    f"selected curve {curve_id!r} has unsupported segment {segment_type!r}")
        if not quote_specs:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has no supported quotes")
        selected[curve_id] = SelectedCurveSpec(
            curve_id, currency,
            (node.findtext("./InterpolationVariable") or "Discount").strip(),
            (node.findtext("./InterpolationMethod") or "LogLinear").strip(),
            (node.findtext("./YieldCurveDayCounter") or "A365").strip(),
            _source_bool(node, "Extrapolation", True, f"curve {curve_id}"),
            (node.findtext("./ExtrapolationMethod") or "ContinuousForward").strip(),
            tuple(quote_specs), zero_convention, index_overrides,
            tuple(helper_segments))
    missing = selected_curve_ids - selected.keys()
    if missing:
        raise UnsupportedInputError(f"selected yield curve definition(s) missing: {sorted(missing)}")
    return selected


__all__ = ["resolve_curve_specs", "resolve_index_overrides"]
