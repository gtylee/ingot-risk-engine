"""Resolve selected ORE direct-zero curve roles into generic curve inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.funding.zero_curve import (
    DirectZeroCurveResult,
    DirectZeroCurveSpec,
    ZeroRatePillar,
    build_direct_zero_curve,
)
from ingot.market_types import ResolvedMarketRole, ZeroRateConventionSpec


@dataclass(frozen=True, slots=True)
class SelectedDirectZeroCurve:
    market_role: ResolvedMarketRole
    object_section: str
    market_key: str
    market_reference: str
    currency: str
    curve_id: str
    result: DirectZeroCurveResult
    quote_ids: tuple[str, ...]
    quote_values: tuple[tuple[str, float], ...]
    quote_residuals: tuple[tuple[str, float], ...]
    source_sha256: tuple[tuple[str, str], ...]


def _bytes(path: str | Path, label: str) -> tuple[Path, bytes]:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise UnsupportedInputError(f"{label} must be a regular source file")
    return source, source.read_bytes()


def _single(root: ET.Element, path: str, label: str) -> ET.Element:
    found = root.findall(path)
    if len(found) != 1:
        raise UnsupportedInputError(f"exactly one {label} is required")
    return found[0]


def _required(node: ET.Element, path: str, label: str) -> str:
    value = (node.findtext(path) or "").strip()
    if not value:
        raise UnsupportedInputError(f"{label} is required")
    return value


def _text_or(node: ET.Element, path: str, default: str) -> str:
    return (node.findtext(path) or default).strip()


def _boolean(node: ET.Element, tag: str, default: bool, label: str) -> bool:
    text = (node.findtext(f"./{tag}") or str(default)).strip().lower()
    if text in {"true", "yes", "1", "y"}:
        return True
    if text in {"false", "no", "0", "n"}:
        return False
    raise UnsupportedInputError(f"invalid {label} boolean {text!r}")


def _day_counter(name: str) -> ql.DayCounter:
    value = name.strip().upper().replace(" ", "")
    if value in {"A360", "ACT/360", "ACTUAL/360"}:
        return ql.Actual360()
    if value in {"A365", "A365F", "ACT/365", "ACT/365F", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    raise UnsupportedInputError(f"unsupported direct-zero day counter {name!r}")


def _calendar(name: str) -> ql.Calendar:
    value = name.strip().upper().replace(" ", "")
    if value == "TARGET":
        return ql.TARGET()
    if value in {"UK", "UNITEDKINGDOM"}:
        return ql.UnitedKingdom()
    if value == "WEEKENDSONLY":
        return ql.WeekendsOnly()
    if value in {"NULL", "NULLCALENDAR"}:
        return ql.NullCalendar()
    raise UnsupportedInputError(f"unsupported direct-zero calendar {name!r}")


def _period(text: str) -> ql.Period:
    match = re.fullmatch(r"\s*([1-9][0-9]*)\s*([DWMY])\s*", text.upper())
    if match is None:
        raise UnsupportedInputError(f"unsupported direct-zero tenor {text!r}")
    return ql.Period(int(match.group(1)), {"D": ql.Days, "W": ql.Weeks,
                                          "M": ql.Months, "Y": ql.Years}[match.group(2)])


def _business_day(name: str) -> int:
    values = {"FOLLOWING": ql.Following, "F": ql.Following,
              "MODIFIEDFOLLOWING": ql.ModifiedFollowing, "MF": ql.ModifiedFollowing,
              "PRECEDING": ql.Preceding, "P": ql.Preceding,
              "UNADJUSTED": ql.Unadjusted, "U": ql.Unadjusted}
    try:
        return values[name.strip().upper()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported zero curve roll convention {name!r}") from exc


def _zero_convention(root: ET.Element, identifier: str) -> ZeroRateConventionSpec:
    node = _single(root, f"./Zero[Id='{identifier}']", f"zero convention {identifier!r}")
    if not _boolean(node, "TenorBased", False, f"zero convention {identifier}"):
        raise UnsupportedInputError("only tenor-based direct zero conventions are supported")
    return ZeroRateConventionSpec(
        identifier,
        _required(node, "./DayCounter", f"zero convention {identifier} DayCounter"),
        (node.findtext("./Compounding") or "Continuous").strip(),
        (node.findtext("./CompoundingFrequency") or "Annual").strip(),
        _required(node, "./TenorCalendar", f"zero convention {identifier} TenorCalendar"),
        int((node.findtext("./SpotLag") or "0").strip()),
        (node.findtext("./SpotCalendar") or "").strip() or None,
        (node.findtext("./RollConvention") or "Following").strip(),
        _boolean(node, "EOM", False, f"zero convention {identifier}"),
    )


def _ql_convention(spec: ZeroRateConventionSpec) -> tuple[int, int]:
    compounding = {"simple": ql.Simple, "continuous": ql.Continuous,
                   "compounded": ql.Compounded}.get(spec.compounding.strip().lower())
    if compounding is None:
        raise UnsupportedInputError(f"unsupported zero compounding {spec.compounding!r}")
    frequencies = {"annual": ql.Annual, "semiannual": ql.Semiannual,
                   "quarterly": ql.Quarterly, "monthly": ql.Monthly,
                   "weekly": ql.Weekly, "daily": ql.Daily}
    frequency = frequencies.get(spec.compounding_frequency.strip().lower())
    if frequency is None:
        if compounding == ql.Compounded:
            raise UnsupportedInputError(
                f"unsupported compounded zero frequency {spec.compounding_frequency!r}")
        frequency = ql.NoFrequency
    return compounding, frequency


def _quote_values(data: bytes, asof: date, quote_ids: tuple[str, ...]
                  ) -> tuple[tuple[str, float], ...]:
    requested = set(quote_ids)
    values: dict[str, float] = {}
    for line in data.decode("utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if len(fields) != 3:
            raise UnsupportedInputError("market quote rows must have date, id, and value")
        day, quote_id, raw_value = fields
        if quote_id not in requested:
            continue
        if day not in {asof.strftime("%Y%m%d"), asof.isoformat()}:
            raise UnsupportedInputError(f"selected quote {quote_id!r} has the wrong asof")
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid selected quote {quote_id!r}") from exc
        if not isfinite(value) or quote_id in values:
            raise UnsupportedInputError(f"selected quote {quote_id!r} is invalid or duplicated")
        values[quote_id] = value
    missing = requested - values.keys()
    if missing:
        raise UnsupportedInputError(f"missing selected direct-zero quote(s): {sorted(missing)}")
    return tuple((key, values[key]) for key in quote_ids)


def build_selected_direct_zero_curve(
    *, asof: date, market_role: ResolvedMarketRole, object_section: str,
    market_key: str, curve_config_file: str | Path, conventions_file: str | Path,
    market_file: str | Path,
) -> SelectedDirectZeroCurve:
    """Resolve one selected market curve, then call the XML-free curve kernel."""
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ValueError("asof must be a calendar date")
    if not isinstance(market_role, ResolvedMarketRole):
        raise TypeError("resolved ORE market role is required")
    if object_section not in {"DiscountingCurves", "IndexForwardingCurves", "YieldCurves"}:
        raise UnsupportedInputError(f"unsupported direct-zero market role {object_section!r}")
    mapping = market_role.objects.get(object_section)
    if mapping is None or market_key not in mapping.values:
        raise UnsupportedInputError(
            f"selected {object_section} role lacks market key {market_key!r}")
    reference = mapping.values[market_key]
    match = re.fullmatch(r"Yield/([A-Za-z]{3})/([A-Za-z0-9_.-]+)", reference)
    if match is None:
        raise UnsupportedInputError(f"unsupported selected yield-curve reference {reference!r}")
    currency, curve_id = match.group(1).upper(), match.group(2)
    config_path, config_bytes = _bytes(curve_config_file, "curve configuration")
    conventions_path, conventions_bytes = _bytes(conventions_file, "conventions")
    market_path, market_bytes = _bytes(market_file, "market quote source")
    try:
        config = ET.fromstring(config_bytes)
        conventions = ET.fromstring(conventions_bytes)
    except ET.ParseError as exc:
        raise UnsupportedInputError("invalid direct-zero XML source") from exc
    node = _single(config, f"./YieldCurves/YieldCurve[CurveId='{curve_id}']",
                   f"selected curve {curve_id!r}")
    if _required(node, "./Currency", f"curve {curve_id} Currency").upper() != currency:
        raise UnsupportedInputError(f"selected curve {curve_id!r} currency differs from market role")
    if (_text_or(node, "./InterpolationVariable", "Discount").lower() != "discount"
            or _text_or(node, "./InterpolationMethod", "LogLinear").lower() != "loglinear"):
        raise UnsupportedInputError(f"selected curve {curve_id!r} uses unsupported interpolation")
    if (node.findtext("./ExtrapolationMethod") or "ContinuousForward").strip() != "ContinuousForward":
        raise UnsupportedInputError(f"selected curve {curve_id!r} uses unsupported extrapolation")
    curve_day_counter = _day_counter(_text_or(node, "./YieldCurveDayCounter", "A365"))
    segments = node.findall("./Segments/*")
    if len(segments) != 1 or segments[0].tag != "Direct":
        raise UnsupportedInputError(f"selected curve {curve_id!r} needs one direct segment")
    segment = segments[0]
    if _required(segment, "./Type", f"curve {curve_id} segment type").lower() != "zero":
        raise UnsupportedInputError(f"selected curve {curve_id!r} is not a direct zero curve")
    convention_id = _required(segment, "./Conventions", f"curve {curve_id} convention reference")
    zero = _zero_convention(conventions, convention_id)
    quote_nodes = segment.findall("./Quotes/Quote")
    quote_ids = tuple((quote.text or "").strip() for quote in quote_nodes)
    if not quote_ids or any(not quote_id for quote_id in quote_ids) or len(set(quote_ids)) != len(quote_ids):
        raise UnsupportedInputError(f"selected curve {curve_id!r} needs unique direct-zero quote IDs")
    pattern = re.compile(
        rf"ZERO/RATE/{re.escape(currency)}/{re.escape(curve_id)}/([^/]+)/([^/]+)")
    quote_specs = []
    for quote_id in quote_ids:
        parts = pattern.fullmatch(quote_id)
        if parts is None:
            raise UnsupportedInputError(
                f"quote {quote_id!r} does not bind to selected curve {currency}/{curve_id}")
        if _day_counter(parts.group(1)).name() != _day_counter(zero.day_counter).name():
            raise UnsupportedInputError(f"quote {quote_id!r} day counter differs from its convention")
        quote_specs.append((quote_id, _period(parts.group(2))))
    values = _quote_values(market_bytes, asof, quote_ids)
    quote_map = dict(values)
    compounding, frequency = _ql_convention(zero)
    spot_calendar = _calendar(zero.spot_calendar) if zero.spot_calendar else ql.NullCalendar()
    direct_spec = DirectZeroCurveSpec(
        asof, tuple(ZeroRatePillar(period, quote_map[quote_id])
                    for quote_id, period in quote_specs),
        _day_counter(zero.day_counter), curve_day_counter, compounding, frequency,
        _calendar(zero.tenor_calendar), spot_calendar, zero.spot_lag,
        _business_day(zero.roll_convention), zero.end_of_month,
        _boolean(node, "Extrapolation", True, f"curve {curve_id}"),
    )
    result = build_direct_zero_curve(direct_spec)
    quote_residuals = tuple((quote_id, result.residuals[index])
                            for index, (quote_id, _) in enumerate(quote_specs))
    if any(abs(value) > 1e-10 for _, value in quote_residuals):
        raise ArithmeticError(f"selected curve {curve_id!r} direct quote repricing failed")
    hashes = tuple((name, sha256(data).hexdigest()) for name, data in (
        ("curveconfig.xml", config_bytes), ("conventions.xml", conventions_bytes),
        (market_path.name, market_bytes)))
    return SelectedDirectZeroCurve(
        market_role, object_section, market_key, reference, currency, curve_id,
        result, quote_ids, values, quote_residuals, hashes)


__all__ = ["SelectedDirectZeroCurve", "build_selected_direct_zero_curve"]
