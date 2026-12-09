"""Parse source-bound ZeroSpread and BMA curve definitions from ORE XML."""
from __future__ import annotations

from datetime import date
import math
import re
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.indices import make_index
from ingot.adapters.ore_exercise_conventions import validate_standard_index_declarations
from ingot.market_builders.bma_ratio_instruments import BmaLegTerms

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawError,
    _period,
)


def xml(raw: bytes, label: str, root_tag: str) -> ET.Element:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError(f"invalid {label} XML") from exc
    if root.tag != root_tag:
        raise CurveBuildingRawError(f"{root_tag} root is required in {label}")
    return root


def selected_curves(root: ET.Element, curve_ids: tuple[str, ...]) -> dict[str, ET.Element]:
    result: dict[str, ET.Element] = {}
    for node in root.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("CurveId") or "").strip()
        if not curve_id:
            raise CurveBuildingRawError("raw YieldCurve ID is empty")
        if curve_id in result:
            raise CurveBuildingRawError(f"raw YieldCurve ID {curve_id} is duplicated")
        result[curve_id] = node
    missing = set(curve_ids) - result.keys()
    if missing:
        raise CurveBuildingRawError(f"selected raw curve {sorted(missing)[0]} is missing")
    return {curve_id: result[curve_id] for curve_id in curve_ids}


def read_quotes(raw: bytes, required: set[str], asof: date) -> dict[str, float]:
    result: dict[str, float] = {}
    try:
        for line in raw.decode("utf-8").splitlines():
            fields = line.split()
            if len(fields) != 3 or fields[1] not in required:
                continue
            if fields[0] != asof.strftime("%Y%m%d") or fields[1] in result:
                raise CurveBuildingRawError(f"duplicate or incorrectly dated raw quote {fields[1]}")
            value = float(fields[2])
            if not math.isfinite(value):
                raise CurveBuildingRawError(f"invalid raw quote {fields[1]}")
            result[fields[1]] = value
    except UnicodeDecodeError as exc:
        raise CurveBuildingRawError("raw market data is not UTF-8") from exc
    missing = required - result.keys()
    if missing:
        raise CurveBuildingRawError(f"raw market quote set is incomplete: {sorted(missing)[0]}")
    return result


def _required_text(node: ET.Element, key: str, label: str) -> str:
    value = (node.findtext(key) or "").strip()
    if not value:
        raise CurveBuildingRawError(f"{label} requires {key}")
    return value


def _unique_id(root: ET.Element, tag: str, identity: str) -> ET.Element:
    matches = [node for node in root.iter(tag) if (node.findtext("Id") or "").strip() == identity]
    if len(matches) != 1:
        raise CurveBuildingRawError(f"configured {tag} {identity} is missing or duplicated")
    return matches[0]


def _quote_period(key: str, *, tokens: int, label: str) -> tuple[list[str], ql.Period]:
    parts = key.split("/")
    if len(parts) != tokens:
        raise CurveBuildingRawError(f"unsupported {label} quote key {key!r}")
    try:
        tenor = _period(parts[-1])
    except CurveBuildingRawError as exc:
        raise CurveBuildingRawError(f"unsupported {label} quote tenor in {key!r}") from exc
    return parts, tenor


def _compounding(raw: str) -> int:
    choices = {
        "Simple": ql.Simple,
        "Compounded": ql.Compounded,
        "Continuous": ql.Continuous,
        "SimpleThenCompounded": ql.SimpleThenCompounded,
        "CompoundedThenSimple": ql.CompoundedThenSimple,
    }
    if raw not in choices:
        raise CurveBuildingRawError(f"unsupported Zero compounding convention {raw!r}")
    return choices[raw]


def _frequency(raw: str) -> int:
    choices = {
        "NoFrequency": ql.NoFrequency,
        "Once": ql.Once,
        "Annual": ql.Annual,
        "Semiannual": ql.Semiannual,
        "EveryFourthMonth": ql.EveryFourthMonth,
        "Quarterly": ql.Quarterly,
        "Bimonthly": ql.Bimonthly,
        "Monthly": ql.Monthly,
        "EveryFourthWeek": ql.EveryFourthWeek,
        "Biweekly": ql.Biweekly,
        "Weekly": ql.Weekly,
        "Daily": ql.Daily,
        "OtherFrequency": ql.OtherFrequency,
    }
    if raw not in choices:
        raise CurveBuildingRawError(f"unsupported Zero compounding frequency {raw!r}")
    return choices[raw]


def zero_definition(
    curve_id: str,
    node: ET.Element,
    conventions: ET.Element,
    quote_values: Mapping[str, float],
    asof: date,
) -> tuple[dict, set[str]]:
    curve_currency = _required_text(node, "Currency", curve_id)
    segments = node.findall("./Segments/ZeroSpread")
    if len(segments) != 1 or len(node.findall("./Segments/*")) != 1:
        raise CurveBuildingRawError(f"{curve_id} must have exactly one ZeroSpread segment")
    segment = segments[0]
    if _required_text(segment, "Type", curve_id) != "Zero Spread":
        raise CurveBuildingRawError(f"{curve_id} has an unsupported ZeroSpread type")
    reference_curve_id = _required_text(segment, "ReferenceCurve", curve_id)
    convention_id = _required_text(segment, "Conventions", curve_id)
    convention = _unique_id(conventions, "Zero", convention_id)
    if _required_text(convention, "TenorBased", convention_id) != "true":
        raise CurveBuildingRawError("only TenorBased=true ZeroSpread conventions are supported")
    day_counter = _required_text(convention, "DayCounter", convention_id)
    if day_counter not in {"A360", "A365"}:
        raise CurveBuildingRawError(f"unsupported Zero day counter {day_counter!r}")
    compounding = _compounding((convention.findtext("Compounding") or "Continuous").strip())
    frequency = _frequency((convention.findtext("CompoundingFrequency") or "Annual").strip())

    quote_keys = tuple((entry.text or "").strip() for entry in segment.findall("./Quotes/Quote"))
    if not quote_keys or len(set(quote_keys)) != len(quote_keys) or any(not key for key in quote_keys):
        raise CurveBuildingRawError(f"{curve_id} has missing or duplicate ZeroSpread quote IDs")
    rows = []
    asof_date = ql.Date.from_date(asof)
    for key in quote_keys:
        parts, period = _quote_period(key, tokens=6, label="ZeroSpread")
        if (
            parts[0:2] != ["ZERO", "YIELD_SPREAD"]
            or parts[2] != curve_currency
            or parts[4] != day_counter
        ):
            raise CurveBuildingRawError(f"ZeroSpread quote {key!r} disagrees with its configured currency/day counter")
        maturity = asof_date + period
        if maturity <= asof_date:
            raise CurveBuildingRawError(f"ZeroSpread quote {key!r} resolves at or before as-of")
        rows.append(
            {
                "curve_id": curve_id,
                "quote_key": key,
                "spread": quote_values[key],
                "maturity": date(maturity.year(), maturity.month(), maturity.dayOfMonth()).isoformat(),
            }
        )
    rows.sort(key=lambda item: (item["maturity"], item["quote_key"]))
    if len({item["maturity"] for item in rows}) != len(rows):
        raise CurveBuildingRawError(f"{curve_id} ZeroSpread quotes resolve to duplicate maturities")
    return {
        "curve_id": curve_id,
        "reference_curve_id": reference_curve_id,
        "compounding": compounding,
        "frequency": frequency,
        "quotes": rows,
    }, {reference_curve_id}


def bma_definition(
    curve_id: str,
    node: ET.Element,
    conventions: ET.Element,
    quote_values: Mapping[str, float],
) -> tuple[dict, set[str], str, str, ql.Period, int]:
    currency = _required_text(node, "Currency", curve_id)
    discount_curve_id = (node.findtext("DiscountCurve") or "").strip()
    segments = node.findall("./Segments/Simple")
    if len(segments) != 1 or len(node.findall("./Segments/*")) != 1:
        raise CurveBuildingRawError(f"{curve_id} must have exactly one BMA Simple segment")
    segment = segments[0]
    if ((node.findtext("InterpolationVariable") or "Discount").strip() != "Discount"
            or (node.findtext("InterpolationMethod") or "LogLinear").strip() != "LogLinear"
            or (node.findtext("YieldCurveDayCounter") or "A365").strip() not in ("A365", "A365F")
            or (segment.findtext("PillarChoice") or "LastRelevantDate").strip() != "LastRelevantDate"
            or (node.findtext("Extrapolation") or "true").strip().lower() not in ("true", "1")
            or (node.findtext("ExtrapolationMethod") or "ContinuousForward").strip() != "ContinuousForward"
            or float(node.findtext("Tolerance") or "1e-12") != 1e-12):
        raise CurveBuildingRawError("unsupported BMA target interpolation, clock or pillar convention")
    if _required_text(segment, "Type", curve_id) != "BMA Basis Swap":
        raise CurveBuildingRawError(f"{curve_id} has an unsupported Simple segment type")
    convention_id = _required_text(segment, "Conventions", curve_id)
    convention = _unique_id(conventions, "BMABasisSwap", convention_id)
    supported_fields = {
        "Id", "Index", "LiborIndex", "BMAIndex",
        "BMAPaymentCalendar", "BMAPaymentConvention", "BMAPaymentLag",
        "IndexPaymentCalendar", "IndexPaymentConvention", "IndexPaymentLag",
        "IndexSettlementDays", "IndexPaymentPeriod",
        # Pinned ORE's BMABasisSwapConvention reads this exact misspelling.
        "OvernightLockouDays",
    }
    tags = [child.tag for child in convention]
    extras = set(tags) - supported_fields
    if extras or len(tags) != len(set(tags)):
        raise CurveBuildingRawError(
            f"BMABasisSwap convention has unsupported or duplicate configured fields: {sorted(extras)}"
        )
    index_id = (convention.findtext("Index") or convention.findtext("LiborIndex") or "").strip()
    bma_index_id = _required_text(convention, "BMAIndex", convention_id)
    if currency != "USD" or bma_index_id != "USD-SIFMA":
        raise CurveBuildingRawError("the supported BMA helper requires its USD-SIFMA convention")
    validate_standard_index_declarations(conventions, lane="BMA helper")
    try:
        index = make_index(index_id)
    except (ValueError, KeyError, RuntimeError) as exc:
        raise CurveBuildingRawError(f"unsupported BMA projection index {index_id!r}") from exc
    if index.currency().code() != currency:
        raise CurveBuildingRawError("BMA projection index currency differs from source")
    overnight = isinstance(index, ql.OvernightIndex)
    index_period = index.tenor()
    bma_index = ql.BMAIndex()
    projection_curve_id = _required_text(segment, "ProjectionCurve", curve_id)
    # Native helper uses the supplied index curve when no external discount is given.
    discount_curve_id = discount_curve_id or projection_curve_id

    def integer(tag, default):
        value = (convention.findtext(tag) or "").strip()
        if not value:
            return default
        if not re.fullmatch(r"[0-9]+", value):
            raise CurveBuildingRawError(f"invalid BMA {tag}")
        return int(value)

    def calendar(tag, default):
        value = (convention.findtext(tag) or "").strip()
        if not value:
            return default
        result = resolve_calendar(value)
        if result is None:
            raise CurveBuildingRawError(f"unsupported BMA calendar {value!r}")
        return result

    def payment_convention(tag):
        value = (convention.findtext(tag) or "Following").strip().upper().replace(" ", "")
        table = {"F": ql.Following, "FOLLOWING": ql.Following,
                 "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
                 "P": ql.Preceding, "PRECEDING": ql.Preceding,
                 "MP": ql.ModifiedPreceding, "MODIFIEDPRECEDING": ql.ModifiedPreceding,
                 "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
        if value not in table:
            raise CurveBuildingRawError(f"unsupported BMA payment convention {value!r}")
        return table[value]

    period = (convention.findtext("IndexPaymentPeriod") or "").strip()
    index_payment_period = _period(period) if period else (
        bma_index.tenor() if overnight else index_period)
    index_settlement_days = integer("IndexSettlementDays", bma_index.fixingDays())
    lockout = integer("OvernightLockouDays", 0)
    if lockout and not overnight:
        raise CurveBuildingRawError("BMA overnight lockout requires an overnight index")
    extended = overnight or any(tag not in {"Id", "Index", "LiborIndex", "BMAIndex"}
                                for tag in tags)
    payment_terms = BmaLegTerms(
        calendar("BMAPaymentCalendar", bma_index.fixingCalendar()),
        payment_convention("BMAPaymentConvention"), integer("BMAPaymentLag", 0),
        calendar("IndexPaymentCalendar", index.fixingCalendar()),
        payment_convention("IndexPaymentConvention"), integer("IndexPaymentLag", 0),
        lockout,
    ) if extended else None

    quote_keys = tuple((entry.text or "").strip() for entry in segment.findall("./Quotes/Quote"))
    if not quote_keys or len(set(quote_keys)) != len(quote_keys) or any(not key for key in quote_keys):
        raise CurveBuildingRawError(f"{curve_id} has missing or duplicate BMA ratio quote IDs")
    quote_rows = []
    for key in quote_keys:
        parts, _ = _quote_period(key, tokens=5, label="BMA")
        if parts[0:2] != ["BMA_SWAP", "RATIO"] or parts[2] != currency:
            raise CurveBuildingRawError(f"BMA quote {key!r} disagrees with its configured index/currency")
        _period(parts[3])
        quote_rows.append(
            {
                "quote_key": key,
                "bma_period": parts[3],
                "tenor": parts[4],
                "ratio": quote_values[key],
            }
        )
    return (
        {
            "curve_id": curve_id,
            "discount_curve_id": discount_curve_id,
            "projection_curve_id": projection_curve_id,
            "index_id": index_id,
            "index_period": str(index_period),
            "index_payment_period": index_payment_period,
            "index_settlement_days": index_settlement_days,
            "payment_terms": payment_terms,
            "quotes": quote_rows,
        },
        {discount_curve_id, projection_curve_id},
        index_id,
        bma_index_id,
        index_period,
        # ORE pins BMAIndexWrapper's business-day convention to
        # ModifiedFollowing before passing it into BMASwapRateHelper.
        # See QuantExt/qle/indexes/bmaindexwrapper.hpp at the pinned source.
        ql.ModifiedFollowing,
    )


__all__ = ["xml", "selected_curves", "read_quotes", "zero_definition", "bma_definition"]
