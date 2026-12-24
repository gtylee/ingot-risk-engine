"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Mapping
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import resolve_index_from_map, find_index_override
from ingot.domain import CapFloorTrade, FXForward, RunRequest, Swap
from ingot.market_types import BuiltMarket, FXSpotConventionSpec, MarketSnapshot
from ingot.market_builders.helper_fixings import selected_curve_history
from .ql_conventions import _date, _source_calendar
from .curves import _make_curve
from .fixings import _project_asof_fixing


def normalize_fx_spot(asof: date, pair: tuple[str, str], market_spot: float,
                      convention: FXSpotConventionSpec, discounts: Mapping) -> float:
    """Roll a spot-settlement quote to the valuation date using both role curves."""
    calendar = _source_calendar(convention.advance_calendar, fallback=ql.NullCalendar())
    assert calendar is not None
    spot_date = calendar.advance(_date(asof), convention.spot_days, ql.Days, ql.Following)
    if pair[0] not in discounts or pair[1] not in discounts:
        raise UnsupportedInputError(f"FX spot {pair[0]}/{pair[1]} requires both currency discount curves")
    return market_spot * discounts[pair[1]].discount(spot_date) / discounts[pair[0]].discount(spot_date)


def _build_market_at_asof(request: RunRequest, snapshot: MarketSnapshot) -> BuiltMarket:
    """Build selected discount/forward curves and as-of FX spots.

    Supports configured direct zeros and simple overnight deposit/OIS helpers.
    Other instrument helper segments fail closed instead of being represented
    by an interpolated proxy.
    """
    if snapshot.asof != request.context.asof:
        raise ValueError("market snapshot asof does not match valuation context")
    if snapshot.base_currency != request.context.base_currency:
        raise ValueError("market snapshot base currency does not match valuation context")
    if snapshot.selected_market_role is None:
        raise UnsupportedInputError("market snapshot lacks its resolved full TodayMarket role")
    curve_names = dict(snapshot.index_forward_curves)
    curve_names.update(snapshot.currency_discount_curves)
    curve_ids = set(curve_names.values()) | set(snapshot.capfloor_stripping_curves.values())
    # Every additional curve must lie in the explicit root dependency closure.
    # Reject extra unbound recipes as well as missing sources.
    while True:
        if not curve_ids <= set(snapshot.curve_specs):
            raise UnsupportedInputError("selected curve requires unselected discount dependency")
        upstream = {snapshot.curve_specs[cid].discount_curve_id for cid in curve_ids
                    if snapshot.curve_specs[cid].discount_curve_id is not None} - curve_ids
        if not upstream:
            break
        curve_ids.update(upstream)
    if curve_ids != set(snapshot.curve_specs):
        raise UnsupportedInputError("selected curve specs differ from resolved market roles")
    for currency, curve_id in snapshot.currency_discount_curves.items():
        reference = snapshot.selected_market_role.objects["DiscountingCurves"].values.get(currency)
        if (reference != f"Yield/{currency}/{curve_id}"
                or snapshot.curve_specs[curve_id].currency != currency):
            raise UnsupportedInputError("discount curve binding changed after selection")
    for index, curve_id in snapshot.index_forward_curves.items():
        reference = snapshot.selected_market_role.objects["IndexForwardingCurves"].values.get(index)
        currency = resolve_index_from_map(index, overrides=snapshot.index_overrides).currency
        if (reference != f"Yield/{currency}/{curve_id}"
                or snapshot.curve_specs[curve_id].currency != currency):
            raise UnsupportedInputError("index forwarding curve binding changed after selection")
    curves: dict[str, ql.YieldTermStructure] = {}
    pending = set(curve_ids)
    while pending:
        ready = []
        for curve_id in sorted(pending):
            dependency = snapshot.curve_specs[curve_id].discount_curve_id
            if dependency is None or dependency == curve_id or dependency in curves:
                ready.append(curve_id)
            elif dependency not in curve_ids:
                raise UnsupportedInputError(
                    f"curve {curve_id!r} requires unselected discount dependency {dependency!r}")
        if not ready:
            raise UnsupportedInputError("selected curve dependency graph is cyclic or incomplete")
        for curve_id in ready:
            dependency = snapshot.curve_specs[curve_id].discount_curve_id
            dependencies = ({dependency: curves[dependency]}
                            if dependency is not None and dependency != curve_id else None)
            fixing_digest = snapshot.curve_specs[curve_id].calibration_fixing_sha256
            if fixing_digest is not None and fixing_digest != snapshot.source_sha256.get("fixing_data_file"):
                raise UnsupportedInputError("calibration fixing source differs from selected market snapshot")
            with selected_curve_history(snapshot.curve_specs[curve_id], request.fixing_selection):
                curves[curve_id] = _make_curve(
                    snapshot.asof, snapshot.curve_specs[curve_id], snapshot.quote_values,
                    dependency_curves=dependencies)
            pending.remove(curve_id)
    discounts: dict[str, ql.YieldTermStructure] = {}
    forwards: dict[str, ql.YieldTermStructure] = {}
    curve_config_digest = snapshot.source_sha256.get("curve_config_file")
    conventions_digest = snapshot.source_sha256.get("conventions_file")
    source_digest = sha256(Path(__file__).read_bytes()).hexdigest()
    provenance: dict[str, dict[str, object]] = {}
    for currency, curve_id in snapshot.currency_discount_curves.items():
        if curve_id not in curves:
            raise UnsupportedInputError(f"missing raw discount curve {curve_id}")
        discounts[currency] = curves[curve_id]
        used_quote_ids = tuple(item.quote_id for item in snapshot.curve_specs[curve_id].quote_specs
                               if item.quote_id in snapshot.quote_values)
        role_object = snapshot.selected_market_role.objects["DiscountingCurves"]
        provenance[f"discount:{currency}"] = {
            "curve_id": curve_id, "quote_ids": used_quote_ids,
            "market_role": snapshot.selected_market_role.role,
            "requested_configuration": snapshot.selected_market_role.requested_configuration,
            "selected_configuration": snapshot.selected_market_role.selected_configuration,
            "object_configuration": role_object.selected_id,
            "object_source": role_object.source_ids[currency],
            "object_reference": role_object.values[currency],
            "curve_currency": snapshot.curve_specs[curve_id].currency,
            "source_sha256": snapshot.source_sha256,
            "zero_convention_id": (snapshot.curve_specs[curve_id].zero_convention.identifier
                                    if snapshot.curve_specs[curve_id].zero_convention else None),
            "curve_config_sha256": curve_config_digest,
            "conventions_sha256": conventions_digest,
            "compiler_source_sha256": source_digest,
            "recipe": "direct-zero" if snapshot.curve_specs[curve_id].zero_convention else "simple-overnight-deposit-ois",
        }
    for index, curve_id in snapshot.index_forward_curves.items():
        if curve_id not in curves:
            raise UnsupportedInputError(f"missing raw forwarding curve {curve_id}")
        forwards[index] = curves[curve_id]
        used_quote_ids = tuple(item.quote_id for item in snapshot.curve_specs[curve_id].quote_specs
                               if item.quote_id in snapshot.quote_values)
        role_object = snapshot.selected_market_role.objects["IndexForwardingCurves"]
        provenance[f"forward:{index}"] = {
            "curve_id": curve_id, "quote_ids": used_quote_ids,
            "market_role": snapshot.selected_market_role.role,
            "requested_configuration": snapshot.selected_market_role.requested_configuration,
            "selected_configuration": snapshot.selected_market_role.selected_configuration,
            "object_configuration": role_object.selected_id,
            "object_source": role_object.source_ids[index],
            "object_reference": role_object.values[index],
            "curve_currency": snapshot.curve_specs[curve_id].currency,
            "source_sha256": snapshot.source_sha256,
            "zero_convention_id": (snapshot.curve_specs[curve_id].zero_convention.identifier
                                    if snapshot.curve_specs[curve_id].zero_convention else None),
            "curve_config_sha256": curve_config_digest,
            "conventions_sha256": conventions_digest,
            "compiler_source_sha256": source_digest,
            "recipe": "direct-zero" if snapshot.curve_specs[curve_id].zero_convention else "simple-overnight-deposit-ois",
        }
    stripping = {}
    for index,curve_id in snapshot.capfloor_stripping_curves.items():
        currency = resolve_index_from_map(index, overrides=snapshot.index_overrides).currency
        if index not in forwards or currency not in discounts or snapshot.curve_specs[curve_id].currency != currency:
            raise UnsupportedInputError("cap/floor stripping dependency differs from its projection/pricing currency")
        reference=f"Yield/{currency}/{curve_id}"
        source_roles=tuple((name,key,obj.source_ids[key])
            for name in ("DiscountingCurves","IndexForwardingCurves","YieldCurves")
            for obj in (snapshot.selected_market_role.objects[name],)
            for key,ref in obj.values.items() if ref==reference)
        if not source_roles:
            raise UnsupportedInputError("cap/floor stripping dependency is not selected by market role")
        stripping[index] = curves[curve_id]
        provenance[f"capfloor-stripping:{index}"] = {
            "curve_id": curve_id, "object_reference": reference, "source_roles": source_roles,
            "curve_currency": currency, "source_sha256": snapshot.source_sha256,
            "quote_ids": tuple(row.quote_id for row in snapshot.curve_specs[curve_id].quote_specs
                               if row.quote_id in snapshot.quote_values),
        }
    fx_asof: dict[tuple[str, str], float] = {}
    fixings = dict(snapshot.fixings)
    requested_indexes = set()
    if request.imply_todays_fixings:
        for trade in request.portfolio:
            if isinstance(trade, CapFloorTrade):
                requested_indexes.add(trade.index)
            elif isinstance(trade, Swap):
                requested_indexes.update(leg.index for leg in trade.legs
                                         if leg.leg_type == "float" and leg.index)
        for index in requested_indexes:
            key = (index, request.context.asof)
            if key in fixings:
                continue
            curve = forwards.get(index)
            if curve is None:
                raise UnsupportedInputError(f"cannot imply as-of fixing for {index}: no forwarding curve")
            fixings[key] = _project_asof_fixing(
                index, request.context.asof, curve,
                override=find_index_override(index, overrides=snapshot.index_overrides))
            curve_id = snapshot.index_forward_curves[index]
            used_quotes = tuple(item.quote_id for item in snapshot.curve_specs[curve_id].quote_specs
                                if item.quote_id in snapshot.quote_values)
            provenance[f"fixing:{index}:{request.context.asof.isoformat()}"] = {
                "origin": "implied-from-forward-curve", "curve_id": curve_id,
                "quote_ids": used_quotes, "curve_config_sha256": curve_config_digest,
                "conventions_sha256": conventions_digest,
                "compiler_source_sha256": source_digest,
            }
    for pair, market_spot in snapshot.fx_spots.items():
        if snapshot.fx_spot_references.get(pair) != f"FX/{pair[0]}/{pair[1]}":
            raise UnsupportedInputError(f"FX spot object binding differs from raw quote pair {pair[0]}/{pair[1]}")
        expected_direct = f"FX/RATE/{pair[0]}/{pair[1]}"
        expected_inverse = f"FX/RATE/{pair[1]}/{pair[0]}"
        source_key = snapshot.fx_spot_source_keys.get(pair, expected_direct)
        if source_key not in (expected_direct, expected_inverse):
            raise UnsupportedInputError(f"FX spot source key differs from selected pair {pair[0]}/{pair[1]}")
        source_value = snapshot.quote_values.get(source_key)
        if source_value is None or not (0.0 < source_value < float("inf")):
            raise UnsupportedInputError(f"FX spot source quote is invalid for {pair[0]}/{pair[1]}")
        effective_value = source_value if source_key == expected_direct else 1.0 / source_value
        if effective_value != market_spot:
            raise UnsupportedInputError(f"FX spot value differs from source quote for {pair[0]}/{pair[1]}")
        convention = snapshot.fx_spot_conventions.get(pair)
        if convention is None:
            raise UnsupportedInputError(
                f"FX spot {pair[0]}/{pair[1]} lacks a resolved source convention")
        provenance[f"fx-spot:{pair[0]}/{pair[1]}"] = {
            "source_quote_id": source_key,
            "source_quote_value": source_value,
            "effective_quote_id": expected_direct,
            "effective_quote_value": market_spot,
            "inverted": source_key == expected_inverse,
            "source_sha256": snapshot.source_sha256,
        }
        fx_asof[pair] = normalize_fx_spot(request.context.asof, pair, market_spot,
                                          convention, discounts)
    return BuiltMarket(snapshot.asof, snapshot.base_currency, discounts, forwards,
                       fx_asof, fixings, provenance, snapshot.index_overrides, stripping,
                       snapshot.fx_spots)


def build_market_from_snapshot(request: RunRequest, snapshot: MarketSnapshot) -> BuiltMarket:
    """Build typed selected curves while restoring QuantLib's global date.

    Raw FX spots are quoted for the pair's spot settlement date. The stored
    as-of spot rolls that value back with ``S_asof = S_spot * DF_quote / DF_base``.
    The ``finally`` block matters because QuantLib evaluation date is process
    global state shared by unrelated callers.
    """
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    try:
        settings.evaluationDate = _date(request.context.asof)
        return _build_market_at_asof(request, snapshot)
    finally:
        settings.evaluationDate = old_date
