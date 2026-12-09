"""Source-selected CCS swaption/FX ATM surfaces and FX spot quotes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.model_inputs.calibration_request_types import CalibrationRequestSet
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_ccs_swaption_config import swaption_source_quote_coordinates
from ingot.calibration.swaption_surface import build_swaption_matrix
from ingot.conventions.calendars import resolve_simple_calendar
from ingot.market.ql_conventions import _bday, _day_counter, _period
from ingot.market_types import ResolvedMarketRole


@dataclass(frozen=True, slots=True)
class CcsSwaptionSurface:
    reference: str
    curve_id: str
    qualifier: str
    short_swap_index_base: str
    swap_index_base: str
    quote_type: str
    quote_keys: tuple[str, ...]
    quote_values: tuple[float, ...]
    max_abs_quote_residual: float
    source_sha256: tuple[tuple[str, str], ...]
    surface: ql.SwaptionVolatilityStructure
    quote_tag: str | None = None

    def __post_init__(self) -> None:
        if (not self.reference or not self.curve_id or not self.qualifier
                or (self.quote_tag is not None and (not self.quote_tag or "/" in self.quote_tag
                                                    or any(c.isspace() for c in self.quote_tag)))
                or not self.short_swap_index_base or not self.swap_index_base
                or self.quote_type not in {"Normal", "Lognormal"}
                or not self.quote_keys or len(self.quote_keys) != len(self.quote_values)
                or not isfinite(self.max_abs_quote_residual)
                or self.max_abs_quote_residual > 1e-12):
            raise ValueError("invalid CCS swaption surface evidence")
        for name in ("quote_keys", "quote_values", "source_sha256"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class CcsFxVolSurface:
    reference: str
    curve_id: str
    pair: str
    spot_reference: str
    foreign_curve_reference: str
    domestic_curve_reference: str
    configured_foreign_curve_reference: str | None
    configured_domestic_curve_reference: str | None
    quote_keys: tuple[str, ...]
    quote_values: tuple[float, ...]
    max_abs_quote_residual: float
    source_sha256: tuple[tuple[str, str], ...]
    calendar: ql.Calendar
    surface: ql.BlackVolTermStructure

    def __post_init__(self) -> None:
        if (not self.reference or not self.curve_id or len(self.pair) != 6
                or not self.spot_reference or not self.foreign_curve_reference
                or not self.domestic_curve_reference or not self.quote_keys
                or len(self.quote_keys) != len(self.quote_values)
                or not isfinite(self.max_abs_quote_residual)
                or self.max_abs_quote_residual > 1e-12
                or ((self.configured_foreign_curve_reference is None)
                    != (self.configured_domestic_curve_reference is None))
                or (self.configured_foreign_curve_reference is not None
                    and (self.configured_foreign_curve_reference != self.foreign_curve_reference
                         or self.configured_domestic_curve_reference != self.domestic_curve_reference))):
            raise ValueError("invalid CCS FX volatility surface evidence")
        for name in ("quote_keys", "quote_values", "source_sha256"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class CcsFxSpot:
    reference: str
    pair: str
    quote_id: str
    value: float

    def __post_init__(self) -> None:
        if (not self.reference or len(self.pair) != 6 or not self.pair.isalpha()
                or not self.quote_id or not isfinite(self.value) or self.value <= 0):
            raise ValueError("invalid CCS source FX spot")


def _one(node: ET.Element, tag: str, *, required: bool = True) -> str:
    matches = node.findall(tag)
    if not matches and not required:
        return ""
    if len(matches) != 1 or (required and not (matches[0].text or "").strip()):
        raise ExposureCcsMarketError(f"{node.tag} requires one {'nonempty ' if required else ''}{tag}")
    return (matches[0].text or "").strip()


def _market_quotes(path: Path, asof: date, selected: set[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ExposureCcsMarketError("CCS market quote source is unavailable or not UTF-8") from exc
    for line in lines:
        fields = line.partition("#")[0].split()
        if len(fields) != 3 or fields[1] not in selected:
            continue
        key = fields[1]
        if fields[0] != asof.strftime("%Y%m%d") or key in result:
            raise ExposureCcsMarketError(f"selected quote {key} is duplicated or has wrong date")
        try:
            value = float(fields[2])
        except ValueError as exc:
            raise ExposureCcsMarketError(f"selected quote {key} is invalid") from exc
        if not isfinite(value) or value <= 0:
            raise ExposureCcsMarketError(f"selected quote {key} must be finite and positive")
        result[key] = value
    missing = selected - result.keys()
    if missing:
        raise ExposureCcsMarketError(f"selected CCS market quote is missing: {sorted(missing)[0]}")
    return result


def _curve_id(reference: str, expected_prefix: str) -> str:
    fields = reference.split("/")
    length = 4 if expected_prefix == "FXVolatility" else 3
    if len(fields) != length or fields[0] != expected_prefix or not fields[-1]:
        raise ExposureCcsMarketError(f"invalid selected ORE object reference {reference!r}")
    return fields[-1]


def _calendar_token(name: str) -> ql.Calendar:
    # Currency aliases match the pinned ORE CalendarParser used when an FX
    # volatility config omits Calendar. Unsupported aliases fail closed.
    calendars = {
        "TARGET": ql.TARGET, "EUR": ql.TARGET,
        "UK": ql.UnitedKingdom, "UNITEDKINGDOM": ql.UnitedKingdom, "GBP": ql.UnitedKingdom,
        "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "USD": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "CHF": ql.Switzerland, "ZUB": ql.Switzerland,
        "JPY": ql.Japan, "JP": ql.Japan,
    }
    simple = resolve_simple_calendar(name)
    if simple is not None:
        return simple
    key = name.strip().upper().replace(" ", "")
    try:
        return calendars[key]()
    except KeyError as exc:
        raise ExposureCcsMarketError(f"unsupported ORE calendar token {name!r}") from exc


def _calendar(name: str) -> ql.Calendar:
    items = tuple(token.strip() for token in name.split(",") if token.strip())
    if not items:
        raise ExposureCcsMarketError("selected volatility calendar is empty")
    result = _calendar_token(items[0])
    for item in items[1:]:
        result = ql.JointCalendar(result, _calendar_token(item), ql.JoinHolidays)
    return result


def _swaption_surface(
    reference: str, config_root: ET.Element, market_file: Path, asof: date,
    source_hashes: Mapping[str, str],
) -> CcsSwaptionSurface:
    curve_id = _curve_id(reference, "SwaptionVolatility")
    matches = [node for node in config_root.findall("./SwaptionVolatilities/SwaptionVolatility")
               if _one(node, "CurveId") == curve_id]
    if len(matches) != 1:
        raise ExposureCcsMarketError(f"selected swaption configuration {curve_id!r} is missing or duplicated")
    node = matches[0]
    vol_type, qtype, quote_tag = swaption_source_quote_coordinates(node)
    short_index, long_index = _one(node, "ShortSwapIndexBase"), _one(node, "SwapIndexBase")
    qualifier = long_index.split("-", 1)[0].upper()
    if short_index.split("-", 1)[0].upper() != qualifier:
        raise ExposureCcsMarketError("swaption config base indexes have different qualifiers")
    options = tuple(item.strip() for item in _one(node, "OptionTenors").split(","))
    swaps = tuple(item.strip() for item in _one(node, "SwapTenors").split(","))
    if (not options or not swaps or len(options) != len(set(options))
            or len(swaps) != len(set(swaps))):
        raise ExposureCcsMarketError(f"swaption surface {curve_id!r} has empty or duplicate tenors")
    # GenericYieldVolatilityCurveConfig::quotes inserts QuoteTag immediately
    # after the source qualifier. A tagged config cannot fall back to a
    # legacy untagged quote even when both exist in market data.
    prefix = f"SWAPTION/{qtype}/{qualifier}/" + (f"{quote_tag}/" if quote_tag else "")
    keys = tuple(f"{prefix}{expiry}/{term}/ATM" for expiry in options for term in swaps)
    quotes = _market_quotes(market_file, asof, set(keys))
    calendar = _calendar(_one(node, "Calendar"))
    bdc = _bday(_one(node, "BusinessDayConvention"))
    dc = _day_counter(_one(node, "DayCounter"))
    matrix = tuple(tuple(quotes[f"{prefix}{expiry}/{term}/ATM"] for term in swaps)
                   for expiry in options)
    extrapolation = (_one(node, "Extrapolation", required=False) or "Flat").casefold()
    if extrapolation not in {"flat", "none"}:
        raise ExposureCcsMarketError(f"unsupported swaption extrapolation {extrapolation!r}")
    try:
        surface = build_swaption_matrix(
            asof=asof, calendar=calendar, business_day_convention=bdc, day_counter=dc,
            option_tenors=options, swap_tenors=swaps, volatilities=matrix,
            quote_type=vol_type, flat_extrapolation=extrapolation == "flat",
        )
    except (ValueError, RuntimeError) as exc:
        raise ExposureCcsMarketError(str(exc)) from exc
    residuals = []
    for expiry in options:
        option_date = calendar.advance(ql.Date.from_date(asof), _period(expiry), bdc)
        for term in swaps:
            key = f"{prefix}{expiry}/{term}/ATM"
            residuals.append(float(surface.volatility(option_date, _period(term), 0.0)) - quotes[key])
    return CcsSwaptionSurface(
        reference=reference, curve_id=curve_id, qualifier=qualifier,
        short_swap_index_base=short_index, swap_index_base=long_index,
        quote_type=vol_type, quote_keys=keys,
        quote_values=tuple(quotes[key] for key in keys),
        max_abs_quote_residual=max(abs(value) for value in residuals),
        source_sha256=tuple((name, source_hashes[name])
                            for name in ("curveConfigFile", "marketDataFile")),
        surface=surface, quote_tag=quote_tag,
    )


def _fx_surface(
    reference: str, config_root: ET.Element, market_file: Path, asof: date,
    source_hashes: Mapping[str, str], selected_spots: Mapping[str, CcsFxSpot],
    foreign_curve_reference: str, domestic_curve_reference: str,
    foreign_currency: str, domestic_currency: str,
    market_roles: Mapping[str, ResolvedMarketRole],
) -> CcsFxVolSurface:
    curve_id = _curve_id(reference, "FXVolatility")
    matches = [node for node in config_root.findall("./FXVolatilities/FXVolatility")
               if _one(node, "CurveId") == curve_id]
    if len(matches) != 1:
        raise ExposureCcsMarketError(f"selected FX volatility config {curve_id!r} is missing or duplicated")
    node = matches[0]
    if _one(node, "Dimension").casefold() != "atm":
        raise ExposureCcsMarketError(f"selected FX volatility surface {curve_id!r} is not ATM")
    spot_reference = _one(node, "FXSpotID")
    spot = selected_spots.get(spot_reference)
    if spot is None:
        raise ExposureCcsMarketError(f"FX volatility config {curve_id!r} selects unbuilt spot {spot_reference!r}")
    pair = spot.pair
    if reference.split("/")[1:] != [pair[:3], pair[3:], curve_id]:
        raise ExposureCcsMarketError(f"selected FX surface {curve_id!r} and spot pair disagree")
    configured_foreign = _one(node, "FXForeignCurveID", required=False) or None
    configured_domestic = _one(node, "FXDomesticCurveID", required=False) or None
    if (configured_foreign is None) != (configured_domestic is None):
        raise ExposureCcsMarketError(
            f"FX volatility config {curve_id!r} must select both foreign and domestic curves")
    if configured_foreign is not None:
        selected_role_pair = any(
            role.objects["DiscountingCurves"].values.get(foreign_currency) == configured_foreign
            and role.objects["DiscountingCurves"].values.get(domestic_currency) == configured_domestic
            for role in market_roles.values()
        )
        if not selected_role_pair:
            raise ExposureCcsMarketError(
                f"FX volatility config {curve_id!r} foreign/domestic curve selectors are not "
                "bound by a selected market role")
        foreign_curve_reference = configured_foreign
        domestic_curve_reference = configured_domestic
    raw_tenors = tuple(item.strip() for item in _one(node, "Expiries").split(","))
    if not raw_tenors or len(raw_tenors) != len(set(raw_tenors)):
        raise ExposureCcsMarketError(f"FX surface {curve_id!r} has empty or duplicate expiries")
    calendar_text = _one(node, "Calendar", required=False) or f"{pair[:3]},{pair[3:]}"
    calendar = _calendar(calendar_text)
    dc = _day_counter(_one(node, "DayCounter", required=False) or "A365")
    asof_date = ql.Date.from_date(asof)
    periods = tuple(_period(value) for value in raw_tenors)
    resolved = sorted((calendar.advance(asof_date, period), period, text)
                      for period, text in zip(periods, raw_tenors))
    by_date = {}
    for expiry, period, text in resolved:
        by_date[expiry] = (period, text)
    pillars = tuple((expiry, text) for expiry, (_, text) in sorted(by_date.items()))
    if len(pillars) < 2:
        raise ExposureCcsMarketError(f"FX volatility surface {curve_id!r} needs at least two expiry dates")
    keys = tuple(f"FX_OPTION/RATE_LNVOL/{pair[:3]}/{pair[3:]}/{tenor}/ATM"
                 for _, tenor in pillars)
    quotes = _market_quotes(market_file, asof, set(keys))
    dates = tuple(expiry for expiry, _ in pillars)
    values = tuple(quotes[key] for key in keys)
    surface = ql.BlackVarianceCurve(asof_date, dates, values, dc, False)
    surface.enableExtrapolation()
    residuals = tuple(float(surface.blackVol(expiry, 0.0, True)) - value
                      for expiry, value in zip(dates, values))
    return CcsFxVolSurface(
        reference, curve_id, pair, spot_reference,
        foreign_curve_reference, domestic_curve_reference,
        configured_foreign, configured_domestic, keys, values,
        max(abs(value) for value in residuals),
        tuple((name, source_hashes[name]) for name in
              ("curveConfigFile", "marketDataFile", "marketConfigFile")),
        calendar, surface,
    )


def _selected_fx_curve_bindings(
    request, roles: Mapping[str, ResolvedMarketRole],
) -> tuple[str, str]:
    if request.family != "FX" or request.fx_orientation is None:
        raise ExposureCcsMarketError("selected FX volatility surface lacks an FX request")
    domestic_currency = request.source_configuration.domestic_currency
    foreign_currency = request.currency
    selected_role = roles.get(request.surface.role)
    if selected_role is None:
        raise ExposureCcsMarketError(
            f"selected FX calibration role {request.surface.role!r} is unavailable")
    mapping = selected_role.objects["DiscountingCurves"].values
    by_currency = {item.object_key: item.object_reference for item in request.discount_curves}
    if set(by_currency) != {domestic_currency, foreign_currency}:
        raise ExposureCcsMarketError("FX request curve currencies differ from its source configuration")
    for currency, reference in by_currency.items():
        if mapping.get(currency) != reference:
            raise ExposureCcsMarketError(
                f"selected FX {currency} curve differs from its resolved calibration role")
    return by_currency[foreign_currency], by_currency[domestic_currency]


def _spot_quotes(
    roles: Mapping[str, ResolvedMarketRole], requests: CalibrationRequestSet,
    market_file: Path, asof: date,
) -> dict[str, CcsFxSpot]:
    selected: dict[str, str] = {}
    for request in requests.requests:
        orientation = request.fx_orientation
        if orientation is None:
            continue
        source = orientation.source_spot_reference
        role = roles.get(source.role)
        if role is None or role.role != source.role:
            raise ExposureCcsMarketError(f"selected spot role {source.role!r} is unavailable")
        reference = role.objects["FxSpots"].values.get(source.object_key)
        if reference != source.object_reference:
            raise ExposureCcsMarketError("calibration request spot differs from selected role mapping")
        if reference in selected and selected[reference] != source.object_key:
            raise ExposureCcsMarketError("one selected FX spot reference maps to different pairs")
        selected[reference] = source.object_key
    key_to_reference = {}
    for reference, pair in selected.items():
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "FX" or parts[1] + parts[2] != pair:
            raise ExposureCcsMarketError(f"selected FX spot reference {reference!r} disagrees with {pair}")
        key_to_reference[f"FX/RATE/{parts[1]}/{parts[2]}"] = reference
    quotes = _market_quotes(market_file, asof, set(key_to_reference))
    return {reference: CcsFxSpot(reference, selected[reference], key, quotes[key])
            for key, reference in key_to_reference.items()}


def build_ccs_volatility_market(
    config_root: ET.Element, market_file: Path, asof: date,
    source_hashes: Mapping[str, str], market_roles: Mapping[str, ResolvedMarketRole],
    requests: CalibrationRequestSet,
) -> tuple[dict[str, CcsSwaptionSurface], dict[str, CcsFxVolSurface], dict[str, CcsFxSpot]]:
    spots = _spot_quotes(market_roles, requests, market_file, asof)
    swap_references = {request.surface.object_reference for request in requests.requests
                       if request.family == "IR"}
    fx_references = {request.surface.object_reference for request in requests.requests
                     if request.family == "FX"}
    swaps = {reference: _swaption_surface(reference, config_root, market_file, asof, source_hashes)
             for reference in sorted(swap_references)}
    requests_by_surface: dict[str, list] = {}
    for request in requests.requests:
        if request.family == "FX":
            requests_by_surface.setdefault(request.surface.object_reference, []).append(request)
    fxvols = {}
    for reference in sorted(fx_references):
        selected_requests = requests_by_surface.get(reference, [])
        if not selected_requests:
            raise ExposureCcsMarketError(f"selected FX surface {reference!r} has no model request")
        bindings = {_selected_fx_curve_bindings(request, market_roles)
                    for request in selected_requests}
        if len(bindings) != 1:
            raise ExposureCcsMarketError(
                f"shared FX surface {reference!r} has inconsistent selected discount curves")
        foreign_curve, domestic_curve = next(iter(bindings))
        request = selected_requests[0]
        fxvols[reference] = _fx_surface(
            reference, config_root, market_file, asof, source_hashes, spots,
            foreign_curve, domestic_curve, request.currency,
            request.source_configuration.domestic_currency, market_roles,
        )
    return swaps, fxvols, spots


__all__ = [
    "CcsFxSpot", "CcsFxVolSurface", "CcsSwaptionSurface", "build_ccs_volatility_market",
]
