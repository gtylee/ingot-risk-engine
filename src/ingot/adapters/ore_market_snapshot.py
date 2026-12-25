"""Resolve selected raw market quotes and roles into immutable snapshots."""
from __future__ import annotations
import csv
from datetime import date, datetime
import xml.etree.ElementTree as ET
from hashlib import sha256
from typing import Mapping
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_selection import resolve_market_roles, resolve_pricing_configuration
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.adapters.ore_fx_spot_orientation import (
    _ORE_FX_DOMINANCE_ORDER as _ORE_FX_DOMINANCE_ORDER,
    ore_dominant_fx_source as _ore_dominant_fx_source,
    select_fx_spot_source,
)
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_index_inputs import resolve_index_overrides, resolve_configured_index
from ingot.adapters.ore_capfloor_vol import capfloor_quote_selections, capfloor_calibration_specs
from ingot.adapters.ore_market_fixings import read_selected_fixings
from ingot.conventions.indices import resolve_index
from ingot.domain import CapFloorTrade, FXForward, FXSwap, RunRequest, Swap


from ingot.market_types import MarketSnapshot, ResolvedMarketRole
from ingot.risk_factors import RiskFactorKey


def _yield_reference(reference: str, label: str) -> tuple[str, str]:
    parts = reference.split("/") if isinstance(reference, str) else ()
    if (len(parts) != 3 or parts[0] != "Yield" or not parts[1] or not parts[2]
            or any(part != part.strip() for part in parts)):
        raise UnsupportedInputError(f"unsupported {label} curve reference {reference!r}")
    return parts[1].upper(), parts[2]


def _selected_mappings(request: RunRequest, *,
                       risk_factor_keys: tuple[RiskFactorKey, ...] | None = None,
                       market_role: str = "pricing",
                       pricing_role: ResolvedMarketRole | None = None) -> tuple[
        ResolvedMarketRole, dict[str, str], dict[str, str], dict[tuple[str, str], str]]:
    if pricing_role is not None:
        if market_role != pricing_role.role or request.market_configuration != pricing_role.requested_configuration:
            raise UnsupportedInputError("resolved pricing market differs from the request selector")
        pricing = pricing_role
    elif market_role == "pricing":
        pricing = resolve_pricing_configuration(request.market_config_file, request.market_configuration)
    else:
        if request.ore_file is None:
            raise UnsupportedInputError("non-pricing market role needs its source ORE entrypoint")
        root = ET.parse(request.ore_file).getroot()
        pricing = resolve_market_roles(root, request.market_config_file).get(market_role)
        if pricing is None:
            raise UnsupportedInputError(f"selected source lacks market role {market_role!r}")
    if risk_factor_keys is not None and any(not isinstance(key, RiskFactorKey) for key in risk_factor_keys):
        raise UnsupportedInputError("risk factor keys must be typed RiskFactorKey values")
    trade_discounts: set[str] = set()
    trade_indices: set[str] = set()
    required_fx_pairs: set[frozenset[str]] = set()
    for trade in request.portfolio:
        if isinstance(trade, Swap):
            for leg in trade.legs:
                trade_discounts.add(leg.currency.upper())
                if leg.leg_type == "float" and leg.index:
                    trade_indices.add(leg.index)
        elif isinstance(trade, CapFloorTrade):
            trade_discounts.add(trade.currency.upper())
            trade_indices.add(trade.index)
        elif isinstance(trade, FXForward):
            currencies = (trade.bought_currency.upper(), trade.sold_currency.upper())
            trade_discounts.update(currencies)
            # A forward's own market FX quote can be independent of both
            # reporting conversions in a shocked, non-arbitrage-free market.
            required_fx_pairs.add(frozenset(currencies))
            trade_discounts.add(request.context.base_currency)
            for currency in currencies:
                if currency != request.context.base_currency:
                    required_fx_pairs.add(frozenset((request.context.base_currency, currency)))
        elif isinstance(trade, FXSwap):
            currencies = (trade.near_bought_currency.upper(), trade.near_sold_currency.upper())
            trade_discounts.update(currencies)
            required_fx_pairs.add(frozenset(currencies))
            trade_discounts.add(request.context.base_currency)
            for currency in currencies:
                if currency != request.context.base_currency:
                    required_fx_pairs.add(frozenset((request.context.base_currency, currency)))
    for currency in tuple(trade_discounts):
        if currency != request.context.base_currency:
            required_fx_pairs.add(frozenset((request.context.base_currency, currency)))
            # Spot settlement normalization uses the local and reporting curves.
            trade_discounts.add(request.context.base_currency)
    required_discounts = set(trade_discounts)
    required_indices = set(trade_indices)
    for key in risk_factor_keys or ():
        if key.kind == "DISCOUNT_CURVE":
            required_discounts.add(key.qualifier)
        elif key.kind == "INDEX_CURVE":
            required_indices.add(key.qualifier)
        elif key.kind == "FX_SPOT":
            currencies = key.qualifier.split("/")
            if len(currencies) != 2:
                raise UnsupportedInputError("FX risk factor must identify an oriented currency pair")
            required_discounts.update(currencies)
            required_fx_pairs.add(frozenset(currencies))
    discounts: dict[str, str] = {}
    forwards: dict[str, str] = {}
    spots: dict[tuple[str, str], str] = {}
    for currency, reference in pricing.objects["DiscountingCurves"].values.items():
        if currency.upper() not in required_discounts:
            continue
        ref_currency, curve_id = _yield_reference(reference, "discount")
        if currency.upper() != ref_currency:
            raise UnsupportedInputError(
                f"discount mapping currency {currency!r} differs from selected reference {reference!r}")
        discounts[currency.upper()] = curve_id
    conventions = ET.parse(request.conventions_file).getroot()
    for index_name, reference in pricing.objects["IndexForwardingCurves"].values.items():
        if index_name not in required_indices:
            continue
        ref_currency, curve_id = _yield_reference(reference, "index-forwarding")
        try:
            index_currency = resolve_configured_index(conventions,index_name,allow_overnight=True)[0].currency
        except ValueError as exc:
            if index_name in required_indices:
                raise UnsupportedInputError(f"unsupported selected index {index_name!r}") from exc
            continue
        if index_currency != ref_currency:
            raise UnsupportedInputError(
                f"index currency {index_currency!r} differs from selected reference {reference!r}")
        forwards[index_name] = curve_id
    for raw_pair, ref in pricing.objects["FxSpots"].values.items():
        pair = raw_pair.upper()
        currencies = frozenset((pair[:3], pair[3:])) if len(pair) == 6 else frozenset()
        parts = ref.split("/") if isinstance(ref, str) else ()
        if (len(pair) != 6 or not pair.isalpha() or len(parts) != 3 or parts[0] != "FX"
                or parts[1] != pair[:3] or parts[2] != pair[3:]
                or any(part != part.strip() for part in parts)):
            raise UnsupportedInputError(f"invalid FX spot mapping {raw_pair!r}")
        if currencies in required_fx_pairs:
            spots[pair[:3], pair[3:]] = ref
    missing_discounts = trade_discounts.difference(discounts)
    missing_indices = trade_indices.difference(forwards)
    if missing_discounts:
        raise UnsupportedInputError(
            f"selected market has no discount curve for required currency {sorted(missing_discounts)[0]}")
    if missing_indices:
        raise UnsupportedInputError(
            f"selected market has no forwarding curve for required index {sorted(missing_indices)[0]}")
    return pricing, discounts, forwards, spots


def load_market_snapshot(request: RunRequest, *,
                         risk_factor_keys: tuple[RiskFactorKey, ...] | None = None,
                         pricing_role: ResolvedMarketRole | None = None,
                         allow_inverse_fx_spots: bool = False) -> MarketSnapshot:
    """Read only the selected configuration's raw quotes, mappings and fixings.

    The snapshot is the immutable boundary between source files and curve
    construction. The complete resolved configuration and per-key fallback
    provenance remain in ``selected_market_role``; materialized discount,
    projection and spot mappings contain only portfolio dependencies and
    explicitly supplied risk factor dependencies. A configured, unrequested
    alias is therefore discoverable in the role but is not a built curve.
    Quotes for unrelated configurations are not silently mixed into the
    selected market.
    """
    pricing, discounts, forwards, spot_refs = _selected_mappings(
        request, risk_factor_keys=risk_factor_keys, pricing_role=pricing_role)
    capfloor_specs = capfloor_calibration_specs(request)
    stripping = {index: spec.stripping_discount_reference.rsplit("/",1)[-1]
                 for index,spec in capfloor_specs.items()}
    selected_curves = set(discounts.values()) | set(forwards.values()) | set(stripping.values())
    curve_specs = resolve_curve_specs(request, selected_curves)
    # Cap/floor stripping is a raw source dependency, not a pricing curve
    # alias. Include declared upstream discount dependencies before reading quotes.
    selected_yields={ref for role_name in ("DiscountingCurves","IndexForwardingCurves","YieldCurves")
                     for ref in pricing.objects[role_name].values.values()}
    while stripping:
        pending = {spec.discount_curve_id for spec in curve_specs.values()
                   if spec.discount_curve_id is not None} - set(curve_specs)
        if not pending:
            break
        resolved = resolve_curve_specs(request, pending)
        if any(f"Yield/{spec.currency}/{cid}" not in selected_yields for cid,spec in resolved.items()):
            raise UnsupportedInputError("cap/floor stripping upstream yield dependency is not selected in the source market")
        curve_specs.update(resolved)
    for index,curve_id in stripping.items():
        if curve_specs[curve_id].currency != capfloor_specs[index].quote_currency:
            raise UnsupportedInputError("cap/floor stripping curve currency differs from its source index")
    for currency, curve_id in discounts.items():
        if curve_specs[curve_id].currency != currency:
            raise UnsupportedInputError(
                f"selected discount reference for {currency} resolves to curve {curve_id} "
                f"configured for {curve_specs[curve_id].currency}")
    index_overrides = resolve_index_overrides(request, forwards)
    for curve_spec in curve_specs.values():
        for index_id, override in curve_spec.index_overrides.items():
            try:
                resolve_index(index_id, override=override)
            except ValueError as exc:
                raise UnsupportedInputError(
                    f"unsupported helper IborIndex override for {index_id!r}: {exc}") from exc
            if index_id in index_overrides and index_overrides[index_id] != override:
                raise UnsupportedInputError(f"conflicting configured index {index_id!r}")
            index_overrides[index_id] = override
    for index_name, curve_id in forwards.items():
        currency = resolve_index(index_name, override=index_overrides.get(index_name)).currency
        if curve_specs[curve_id].currency != currency:
            raise UnsupportedInputError(
                f"selected index reference for {index_name} resolves to curve {curve_id} "
                f"configured for {curve_specs[curve_id].currency}")
    required_pairs = set()
    for trade in request.portfolio:
        if isinstance(trade, FXForward):
            currencies = (trade.bought_currency, trade.sold_currency)
        elif isinstance(trade, FXSwap):
            currencies = (trade.near_bought_currency, trade.near_sold_currency)
        elif isinstance(trade, CapFloorTrade):
            currencies = (trade.currency,)
        else:
            currencies = tuple(leg.currency for leg in trade.legs)
        if isinstance(trade, (FXForward, FXSwap)):
            required_pairs.update((currencies, currencies[::-1]))
        for currency in currencies:
            if currency != request.context.base_currency:
                required_pairs.add((request.context.base_currency, currency))
                required_pairs.add((currency, request.context.base_currency))
    for key in risk_factor_keys or ():
        if key.kind == "FX_SPOT":
            pair = key.qualifier.split("/")
            if len(pair) == 2:
                required_pairs.add((pair[0], pair[1]))
    required_quote_ids = {
        quote_spec.quote_id
        for curve_spec in curve_specs.values()
        for quote_spec in curve_spec.quote_specs
    }
    for pair in required_pairs:
        reference = spot_refs.get(pair)
        if reference:
            parts = reference.split("/")
            if len(parts) == 3:
                required_quote_ids.add(f"FX/RATE/{parts[1]}/{parts[2]}")
    for curve_id, curve_spec in curve_specs.items():
        for quote_spec in curve_spec.quote_specs:
            if quote_spec.segment_type.lower() != "zero":
                continue
            quote_currency = quote_spec.quote_id.split("/")[2].upper()
            if quote_currency != curve_spec.currency:
                raise UnsupportedInputError(
                    f"zero quote {quote_spec.quote_id!r} currency differs from selected curve "
                    f"{curve_spec.currency}/{curve_id}")
    selected_volatility = capfloor_quote_selections(request)
    raw: dict[str, float] = {}
    # The bounded fixed-leg ordinary route also accepts ORE's ISO quote dates.
    single_fixed = bool(request.portfolio) and all(
        isinstance(trade, Swap) and len(trade.legs) == 1
        and trade.legs[0].leg_type == "fixed" for trade in request.portfolio)
    sources = (request.market_data_sources.paths if request.market_data_sources is not None
               else (request.market_data_file,))
    for source_path in sources:
        for line_no, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.partition("#")[0].strip()
            if not line:
                continue
            comma_delimited = "," in line
            if comma_delimited:
                try:
                    fields = next(csv.reader((line,), skipinitialspace=True))
                except (csv.Error, StopIteration) as exc:
                    raise ValueError(
                        f"invalid comma-delimited market record on line {line_no}") from exc
                fields = [field.strip() for field in fields]
            else:
                fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"invalid market record on line {line_no}: expected date, quote id, value")
            qdate, qid, value_text = fields
            if (qid not in required_quote_ids and not qid.startswith("FX/RATE/")
                    and not any(selector.coordinate(qid) is not None for selector in selected_volatility)):
                continue
            date_format = "%Y-%m-%d" if comma_delimited or single_fixed and "-" in qdate else "%Y%m%d"
            try:
                qdate_obj = datetime.strptime(qdate, date_format).date()
            except ValueError as exc:
                raise ValueError(f"invalid market date on line {line_no}: {qdate!r}") from exc
            if qdate_obj.strftime(date_format) != qdate:
                raise ValueError(f"invalid market date on line {line_no}: {qdate!r}")
            if qdate_obj != request.context.asof:
                continue
            try:
                value = float(value_text)
            except ValueError as exc:
                raise ValueError(f"invalid market quote on line {line_no}: {line!r}") from exc
            if not (-float("inf") < value < float("inf")):
                raise ValueError(f"non-finite market quote on line {line_no}: {line!r}")
            if qid in raw:
                if request.market_data_sources is not None:
                    continue
                raise ValueError(f"duplicate market quote {qid!r} for {qdate}")
            raw[qid] = value
    for selector in selected_volatility:
        selector.validate_quotes(raw)
    parsed_curves: dict[str, tuple[tuple[str, float], ...]] = {}
    for curve, curve_spec in curve_specs.items():
        entries = []
        for quote_spec in curve_spec.quote_specs:
            qid = quote_spec.quote_id
            # The selected curve recipe already validated the typed source key.
            if qid not in raw:
                if quote_spec.optional:
                    continue
                raise ValueError(f"missing raw quote {qid!r} required by curve {curve}")
            entries.append((qid, raw[qid]))
        parsed_curves[curve] = tuple(entries)
    if type(allow_inverse_fx_spots) is not bool:
        raise TypeError("allow_inverse_fx_spots must be bool")
    spots: dict[tuple[str, str], float] = {}
    spot_source_keys: dict[tuple[str, str], str] = {}
    for pair, reference in spot_refs.items():
        if pair not in required_pairs:
            continue
        parts = reference.split("/")
        source_id, value = select_fx_spot_source(
            raw, parts[1], parts[2], allow_inverse=allow_inverse_fx_spots)
        spots[pair] = value
        spot_source_keys[pair] = source_id
    fixing_source = read_selected_fixings(request)
    source_sha256 = {
        "curve_config_file": sha256(request.curve_config_file.read_bytes()).hexdigest(),
        "conventions_file": sha256(request.conventions_file.read_bytes()).hexdigest(),
        "market_config_file": sha256(request.market_config_file.read_bytes()).hexdigest(),
        "market_data_file": (sha256(request.market_data_file.read_bytes()).hexdigest()
            if request.market_data_sources is None else sha256(
                "\n".join(f"{path}:{digest}" for path, digest in zip(
                    request.market_data_sources.paths, request.market_data_sources.sha256, strict=True
                )).encode()).hexdigest()),
    }
    if request.curve_config_override_file is not None:
        source_sha256["curve_config_override_file"] = request.curve_config_override_sha256
    if fixing_source.source_sha256 is not None:
        source_sha256["fixing_data_file"] = (fixing_source.source_sha256
            if request.fixing_data_sources is None else sha256(
                "\n".join(f"{path}:{digest}" for path, digest in zip(
                    request.fixing_data_sources.paths, request.fixing_data_sources.sha256,
                    strict=True)).encode()).hexdigest())
    if calendar_file := request.source_files.get("calendarAdjustment"):
        source_sha256["calendar_adjustment_file"] = sha256(calendar_file.read_bytes()).hexdigest()
    fx_spot_conventions = {
        pair: resolve_fx_spot_convention(request.conventions_file, pair)
        for pair in spots
    }
    return MarketSnapshot(request.context.asof, request.context.base_currency, raw,
                          parsed_curves, discounts, forwards, spots, pricing,
                          curve_specs, spot_refs, source_sha256, index_overrides,
                          fx_spot_conventions, fixing_source.fixings, stripping,
                          spot_source_keys)
