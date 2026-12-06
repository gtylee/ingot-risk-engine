"""Resolve source-bound raw ORE market inputs into typed snapshots."""
from __future__ import annotations
from datetime import datetime
from hashlib import sha256
from typing import Mapping
import xml.etree.ElementTree as ET
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.conventions.indices import resolve_index
from ingot.domain import CapFloorTrade, FXForward, RunRequest, Swap
from ingot.market_types import (CurveQuoteSpec, MarketSnapshot, IndexOverrideSpec,
                                ResolvedMarketRole, SelectedCurveSpec,
                                ZeroRateConventionSpec)


def _yield_reference(reference: str, label: str) -> tuple[str, str]:
    parts = reference.split("/") if isinstance(reference, str) else ()
    if (len(parts) != 3 or parts[0] != "Yield" or not parts[1] or not parts[2]
            or any(part != part.strip() for part in parts)):
        raise UnsupportedInputError(f"unsupported {label} curve reference {reference!r}")
    return parts[1].upper(), parts[2]


def _selected_mappings(request: RunRequest) -> tuple[
        ResolvedMarketRole, dict[str, str], dict[str, str], dict[tuple[str, str], str]]:
    pricing = resolve_pricing_configuration(request.market_config_file, request.market_configuration)
    discounts: dict[str, str] = {}
    forwards: dict[str, str] = {}
    spots: dict[tuple[str, str], str] = {}
    for currency, reference in pricing.objects["DiscountingCurves"].values.items():
        ref_currency, curve_id = _yield_reference(reference, "discount")
        if currency.upper() != ref_currency:
            raise UnsupportedInputError(
                f"discount mapping currency {currency!r} differs from selected reference {reference!r}")
        discounts[currency.upper()] = curve_id
    for index_name, reference in pricing.objects["IndexForwardingCurves"].values.items():
        ref_currency, curve_id = _yield_reference(reference, "index-forwarding")
        try:
            index_currency = resolve_index(index_name).currency
        except ValueError as exc:
            raise UnsupportedInputError(f"unsupported selected index {index_name!r}") from exc
        if index_currency != ref_currency:
            raise UnsupportedInputError(
                f"index currency {index_currency!r} differs from selected reference {reference!r}")
        forwards[index_name] = curve_id
    for raw_pair, ref in pricing.objects["FxSpots"].values.items():
        pair = raw_pair.upper()
        parts = ref.split("/") if isinstance(ref, str) else ()
        if (len(pair) != 6 or not pair.isalpha() or len(parts) != 3 or parts[0] != "FX"
                or parts[1] != pair[:3] or parts[2] != pair[3:]
                or any(part != part.strip() for part in parts)):
            raise UnsupportedInputError(f"invalid FX spot mapping {raw_pair!r}")
        spots[pair[:3], pair[3:]] = ref
    return pricing, discounts, forwards, spots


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


def _source_index_overrides(request: RunRequest,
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


def _curve_build_specs(request: RunRequest, selected_curve_ids: set[str]) -> dict[str, SelectedCurveSpec]:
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
        index_overrides: dict[str, IndexOverrideSpec] = {}
        zero_convention = None
        for segment in segments:
            segment_type = (segment.findtext("./Type") or "").strip()
            convention_id = (segment.findtext("./Conventions") or "").strip()
            if not segment_type or not convention_id:
                raise UnsupportedInputError(
                    f"selected curve {curve_id!r} segment needs explicit type and convention reference")
            for quote_node in segment.findall("./Quotes/Quote"):
                quote_id = (quote_node.text or "").strip()
                if not quote_id:
                    raise UnsupportedInputError(f"selected curve {curve_id!r} has an empty quote identifier")
                optional_text = quote_node.get("optional", "false").strip().lower()
                if optional_text not in {"true", "false"}:
                    raise UnsupportedInputError(f"selected quote {quote_id!r} has invalid optional flag")
                quote_specs.append(CurveQuoteSpec(quote_id, quote_id.split("/")[-1],
                                                  optional_text == "true", segment_type,
                                                  convention_id))
            if segment_type == "Deposit":
                deposit_matches = [item for item in conventions.findall("./Deposit")
                                   if (item.findtext("./Id") or "").strip() == convention_id]
                if len(deposit_matches) != 1:
                    raise UnsupportedInputError(
                        f"selected Deposit convention {convention_id!r} is missing or duplicated")
                deposit = deposit_matches[0]
                index_based = (deposit.findtext("./IndexBased") or "").strip().lower()
                if index_based in {"true", "yes", "1"}:
                    index_name = (deposit.findtext("./Index") or "").strip()
                    if not index_name:
                        raise UnsupportedInputError(
                            f"index-based Deposit convention {convention_id!r} lacks Index")
                    for quote_spec in (item for item in quote_specs
                                       if item.convention_id == convention_id
                                       and item.segment_type == segment_type):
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
            elif segment_type == "OIS":
                ois_matches = [item for item in conventions.findall("./OIS")
                               if (item.findtext("./Id") or "").strip() == convention_id]
                if len(ois_matches) != 1:
                    raise UnsupportedInputError(
                        f"selected OIS convention {convention_id!r} is missing or duplicated")
                index_name = (ois_matches[0].findtext("./Index") or "").strip()
                if not index_name:
                    raise UnsupportedInputError(
                        f"selected OIS convention {convention_id!r} lacks Index")
                try:
                    index_id = resolve_index(index_name).name
                except ValueError as exc:
                    raise UnsupportedInputError(
                        f"unsupported OIS index {index_name!r} in {convention_id!r}: {exc}") from exc
                override = _index_override(conventions, index_id)
                if override is not None:
                    index_overrides[index_id] = override
            if segment.tag == "Direct" and segment_type.lower() == "zero":
                if len(segments) != 1 or zero_convention is not None:
                    raise UnsupportedInputError("ORE direct zero curves require exactly one zero segment")
                zero_convention = _zero_convention(conventions, convention_id)
        if not quote_specs:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has no supported quotes")
        selected[curve_id] = SelectedCurveSpec(
            curve_id, currency,
            (node.findtext("./InterpolationVariable") or "Discount").strip(),
            (node.findtext("./InterpolationMethod") or "LogLinear").strip(),
            (node.findtext("./YieldCurveDayCounter") or "A365").strip(),
            _source_bool(node, "Extrapolation", True, f"curve {curve_id}"),
            (node.findtext("./ExtrapolationMethod") or "ContinuousForward").strip(),
            tuple(quote_specs), zero_convention, index_overrides)
    missing = selected_curve_ids - selected.keys()
    if missing:
        raise UnsupportedInputError(f"selected yield curve definition(s) missing: {sorted(missing)}")
    return selected


def load_market_snapshot(request: RunRequest) -> MarketSnapshot:
    """Read only the selected configuration's raw quotes, mappings and fixings.

    The snapshot is the immutable boundary between source files and curve
    construction. Quotes for unrelated configurations are not silently mixed
    into the selected market.
    """
    pricing, discounts, forwards, spot_refs = _selected_mappings(request)
    selected_curves = set(discounts.values()) | set(forwards.values())
    curve_specs = _curve_build_specs(request, selected_curves)
    for currency, curve_id in discounts.items():
        if curve_specs[curve_id].currency != currency:
            raise UnsupportedInputError(
                f"selected discount reference for {currency} resolves to curve {curve_id} "
                f"configured for {curve_specs[curve_id].currency}")
    index_overrides = _source_index_overrides(request, forwards)
    for curve_spec in curve_specs.values():
        for index_id, override in curve_spec.index_overrides.items():
            try:
                resolve_index(index_id, override=override)
            except ValueError as exc:
                raise UnsupportedInputError(
                    f"unsupported helper IborIndex override for {index_id!r}: {exc}") from exc
            index_overrides[index_id] = override
    for index_name, curve_id in forwards.items():
        currency = resolve_index(index_name, override=index_overrides.get(index_name)).currency
        if curve_specs[curve_id].currency != currency:
            raise UnsupportedInputError(
                f"selected index reference for {index_name} resolves to curve {curve_id} "
                f"configured for {curve_specs[curve_id].currency}")
    raw: dict[str, float] = {}
    asof_text = request.context.asof.strftime("%Y%m%d")
    for line_no, line in enumerate(request.market_data_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"invalid market record on line {line_no}: expected date, quote id, value")
        qdate, qid, value_text = fields
        try:
            qdate_obj = datetime.strptime(qdate, "%Y%m%d").date()
        except ValueError as exc:
            raise ValueError(f"invalid market date on line {line_no}: {qdate!r}") from exc
        if qdate_obj.strftime("%Y%m%d") != qdate:
            raise ValueError(f"invalid market date on line {line_no}: {qdate!r}")
        if qdate != asof_text:
            continue
        if qid in raw:
            raise ValueError(f"duplicate market quote {qid!r} for {qdate}")
        try:
            value = float(value_text)
        except ValueError as exc:
            raise ValueError(f"invalid market quote on line {line_no}: {line!r}") from exc
        if not (-float("inf") < value < float("inf")):
            raise ValueError(f"non-finite market quote on line {line_no}: {line!r}")
        raw[qid] = value
    parsed_curves: dict[str, tuple[tuple[str, float], ...]] = {}
    for curve, curve_spec in curve_specs.items():
        entries = []
        for quote_spec in curve_spec.quote_specs:
            qid = quote_spec.quote_id
            parts = qid.split("/")
            supported = ((parts[0].upper() == "ZERO" and len(parts) == 6)
                         or (parts[0].upper() == "MM" and len(parts) in (5, 6))
                         or (parts[0].upper() == "IR_SWAP" and len(parts) in (6, 7)))
            if not supported:
                raise UnsupportedInputError(f"unsupported curve quote identifier {qid!r}")
            if qid not in raw:
                if quote_spec.optional:
                    continue
                raise ValueError(f"missing raw quote {qid!r} required by curve {curve}")
            entries.append((qid, raw[qid]))
        parsed_curves[curve] = tuple(entries)
    spots: dict[tuple[str, str], float] = {}
    required_pairs = set()
    for trade in request.portfolio:
        if isinstance(trade, FXForward):
            for currency in (trade.bought_currency, trade.sold_currency):
                if currency != request.context.base_currency:
                    required_pairs.add((request.context.base_currency, currency))
                    required_pairs.add((currency, request.context.base_currency))
    for pair, reference in spot_refs.items():
        if pair not in required_pairs:
            continue
        parts = reference.split("/")
        raw_id = f"FX/RATE/{parts[1]}/{parts[2]}"
        if raw_id not in raw:
            raise ValueError(f"missing raw FX spot quote for {pair[0]}{pair[1]} ({raw_id})")
        value = raw[raw_id]
        if value <= 0:
            raise ValueError(f"FX spot {raw_id!r} must be positive")
        spots[pair] = value
    source_sha256 = {
        "curve_config_file": sha256(request.curve_config_file.read_bytes()).hexdigest(),
        "conventions_file": sha256(request.conventions_file.read_bytes()).hexdigest(),
        "market_config_file": sha256(request.market_config_file.read_bytes()).hexdigest(),
        "market_data_file": sha256(request.market_data_file.read_bytes()).hexdigest(),
    }
    fx_spot_conventions = {
        pair: resolve_fx_spot_convention(request.conventions_file, pair)
        for pair in spots
    }
    return MarketSnapshot(request.context.asof, request.context.base_currency, raw,
                          parsed_curves, discounts, forwards, spots, pricing,
                          curve_specs, spot_refs, source_sha256, index_overrides,
                          fx_spot_conventions)
