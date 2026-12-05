"""Pinned raw QuantLib recipes for the CurveBuilding report inputs.

The supported curves are built from the original quote file and the exact
curve/convention definitions shipped with ORE bf423b2b.  Each bootstrap is
checked by repricing its own rate helpers before fixed discount nodes leave the
worker process.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.market_builders.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.market_builders.exposure_usd import ExposureUsdSources, build_exposure_usd_closure


class CurveBuildingRawError(ValueError):
    """Raw source does not match a supported CurveBuilding recipe."""


@dataclass(frozen=True, slots=True)
class CurveBuildingRawSources:
    curve_config: Path
    shared_curve_config: Path
    conventions: Path
    market_data: Path
    asof: date = date(2016, 2, 5)


@dataclass(frozen=True, slots=True)
class CurveBuildingRawPillar:
    curve_id: str
    quote_key: str
    quote: float
    maturity: date
    implied_quote: float
    residual: float


@dataclass(frozen=True, slots=True)
class CurveBuildingRawClosure:
    """Frozen curve nodes and independent rate-helper repricing evidence."""

    asof: date
    curve_nodes: tuple[tuple[str, tuple[tuple[date, float], ...]], ...]
    pillars: tuple[CurveBuildingRawPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    recipe: str

    def __post_init__(self) -> None:
        nodes = tuple(
            (curve_id, tuple((day, float(value)) for day, value in values))
            for curve_id, values in self.curve_nodes
        )
        if (
            self.recipe not in {"discount-ratio", "consistency-ois"}
            or not nodes
            or len({curve_id for curve_id, _ in nodes}) != len(nodes)
            or any(
                not values
                or values[0][0] != self.asof
                or any(right[0] <= left[0] for left, right in zip(values, values[1:]))
                or any(not math.isfinite(value) or value <= 0 for _, value in values)
                for _, values in nodes
            )
            or not self.pillars
            or any(
                not pillar.curve_id
                or not pillar.quote_key
                or not math.isfinite(pillar.quote)
                or not math.isfinite(pillar.implied_quote)
                or not math.isfinite(pillar.residual)
                or abs(pillar.residual) > 1e-8
                for pillar in self.pillars
            )
            or not self.source_sha256
            or len({name for name, _ in self.source_sha256}) != len(self.source_sha256)
            or any(
                not name
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                for name, digest in self.source_sha256
            )
        ):
            raise ValueError("raw CurveBuilding curve closure is incomplete")
        object.__setattr__(self, "curve_nodes", nodes)
        object.__setattr__(self, "pillars", tuple(self.pillars))
        object.__setattr__(self, "source_sha256", tuple(self.source_sha256))

    @property
    def curves(self) -> Mapping[str, ql.YieldTermStructure]:
        result: dict[str, ql.YieldTermStructure] = {}
        for curve_id, values in self.curve_nodes:
            curve = ql.DiscountCurve(
                [ql.Date(day.day, day.month, day.year) for day, _ in values],
                [value for _, value in values],
                ql.Actual365Fixed(),
            )
            curve.enableExtrapolation()
            result[curve_id] = curve
        return MappingProxyType(result)

    @property
    def max_abs_residual(self) -> float:
        return max(abs(pillar.residual) for pillar in self.pillars)


ORE_SOURCE_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_ASOF = date(2016, 2, 5)
_SHARED_CURVE_CONFIG_SHA256 = "56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f"
_DISCOUNT_RATIO_CONFIG_SHA256 = "39d4e90393d87cebe5643dd037d9b7ac0fd5e22f80f5a706e176c5e9bdcd80eb"
_CONVENTIONS_SHA256 = "50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef"
_MARKET_SHA256 = "9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa"
_RESIDUAL_LIMIT = 1e-8


def _series(prefix: str, tenors: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(prefix + tenor for tenor in tenors)


_GBP_OIS = (
    "1W", "2W", "1M", "2M", "3M", "4M", "5M", "6M", "7M", "8M", "9M", "10M",
    "11M", "12M", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y", "15Y",
    "20Y", "25Y", "30Y", "40Y", "50Y",
)
_CHF_OIS = (
    "1M", "2M", "3M", "4M", "5M", "6M", "7M", "8M", "9M", "10M", "11M", "1Y",
    "1Y3M", "1Y6M", "1Y9M", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "10Y",
    "12Y", "15Y", "20Y", "25Y", "30Y",
)
_JPY_OIS = (
    "1M", "2M", "3M", "4M", "5M", "6M", "9M", "1Y", "1Y6M", "2Y", "3Y", "4Y",
    "5Y", "7Y", "10Y", "12Y", "15Y", "20Y", "25Y", "30Y",
)
_GBP6M_SWAPS = (
    "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y", "12Y", "15Y", "20Y",
    "25Y", "30Y",
)
_CHF3M_SWAPS = ("2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y", "25Y", "30Y")
_CHF6M_SWAPS = _GBP6M_SWAPS
_JPY6M_SWAPS = _GBP6M_SWAPS
_GBP6M_FRAS = ("1M", "2M", "3M", "4M", "5M", "6M", "1Y")
_CHF6M_FRAS = ("1M", "2M", "3M", "4M", "5M", "6M")


_CURVE_RECIPES = {
    "GBP1D": (
        ("OIS", "GBP-OIS-CONVENTIONS", _series("IR_SWAP/RATE/GBP/0D/1D/", _GBP_OIS)),
    ),
    "GBP3M": (
        ("Deposit", "GBP-DEPOSIT", _series("MM/RATE/GBP/0D/", ("1W", "1M", "2M", "3M"))),
        (
            "Tenor Basis Swap",
            "GBP-LIBOR-3M-6M-BASIS-CONVENTIONS",
            _series("BASIS_SWAP/BASIS_SPREAD/6M/3M/GBP/", ("1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y", "30Y", "40Y", "50Y", "60Y", "70Y")),
        ),
    ),
    "GBP6M": (
        ("Deposit", "GBP-DEPOSIT", _series("MM/RATE/GBP/0D/", ("1W", "1M", "2M", "3M", "6M"))),
        ("FRA", "GBP-6M-FRA", tuple(f"FRA/RATE/GBP/{tenor}/6M" for tenor in _GBP6M_FRAS)),
        ("Swap", "GBP-6M-SWAP-CONVENTIONS", _series("IR_SWAP/RATE/GBP/0D/6M/", _GBP6M_SWAPS)),
    ),
    "CHF1D": (
        ("Deposit", "CHF-TOIS-CONVENTIONS", ("MM/RATE/CHF/0D/1D",)),
        ("OIS", "CHF-OIS-CONVENTIONS", _series("IR_SWAP/RATE/CHF/2D/1D/", _CHF_OIS)),
    ),
    "CHF3M": (
        ("Deposit", "CHF-LIBOR-CONVENTIONS", _series("MM/RATE/CHF/2D/", ("1W", "1M", "3M"))),
        ("FRA", "CHF-3M-FRA-CONVENTIONS", ()),
        ("Swap", "CHF-3M-SWAP-CONVENTIONS", _series("IR_SWAP/RATE/CHF/2D/3M/", _CHF3M_SWAPS)),
    ),
    "CHF6M": (
        ("Deposit", "CHF-LIBOR-CONVENTIONS", _series("MM/RATE/CHF/2D/", ("1W", "2W", "3W", "1M", "2M", "3M", "6M"))),
        ("FRA", "CHF-6M-FRA-CONVENTIONS", tuple(f"FRA/RATE/CHF/{tenor}/6M" for tenor in _CHF6M_FRAS)),
        ("Swap", "CHF-6M-SWAP-CONVENTIONS", _series("IR_SWAP/RATE/CHF/2D/6M/", _CHF6M_SWAPS)),
    ),
    "JPY1D": (
        ("OIS", "JPY-OIS-CONVENTIONS", _series("IR_SWAP/RATE/JPY/2D/1D/", _JPY_OIS)),
    ),
    "JPY6M": (
        ("Deposit", "JPY-LIBOR-CONVENTIONS", _series("MM/RATE/JPY/2D/", ("1W", "1M", "2M", "3M"))),
        ("Swap", "JPY-LIBOR-6M-SWAP-CONVENTIONS", _series("IR_SWAP/RATE/JPY/2D/6M/", _JPY6M_SWAPS)),
    ),
}
_CONVENTION_FIELDS: Mapping[str, tuple[str, Mapping[str, str]]] = {
    "GBP-OIS-CONVENTIONS": ("OIS", {"SpotLag": "0", "Index": "GBP-SONIA", "FixedDayCounter": "A365", "PaymentLag": "0", "EOM": "false", "FixedFrequency": "Annual", "FixedConvention": "Following", "FixedPaymentConvention": "Following", "Rule": "Backward", "RateCutoff": "1"}),
    "GBP-DEPOSIT": ("Deposit", {"IndexBased": "true", "Index": "GBP-LIBOR"}),
    "GBP-6M-FRA": ("FRA", {"Index": "GBP-LIBOR-6M"}),
    "GBP-6M-SWAP-CONVENTIONS": ("Swap", {"FixedCalendar": "UK", "FixedFrequency": "Semiannual", "FixedConvention": "MF", "FixedDayCounter": "A365", "Index": "GBP-LIBOR-6M"}),
    "GBP-LIBOR-3M-6M-BASIS-CONVENTIONS": ("TenorBasisSwap", {"PayIndex": "GBP-LIBOR-6M", "ReceiveIndex": "GBP-LIBOR-3M"}),
    "CHF-TOIS-CONVENTIONS": ("Deposit", {"IndexBased": "true", "Index": "CHF-TOIS"}),
    "CHF-OIS-CONVENTIONS": ("OIS", {"SpotLag": "1", "Index": "CHF-TOIS", "FixedDayCounter": "30/360", "PaymentLag": "2", "EOM": "false", "FixedFrequency": "Annual", "FixedConvention": "Following", "FixedPaymentConvention": "Following", "Rule": "Backward", "RateCutoff": "1"}),
    "CHF-LIBOR-CONVENTIONS": ("Deposit", {"IndexBased": "true", "Index": "CHF-LIBOR"}),
    "CHF-3M-FRA-CONVENTIONS": ("FRA", {"Index": "CHF-LIBOR-3M"}),
    "CHF-6M-FRA-CONVENTIONS": ("FRA", {"Index": "CHF-LIBOR-6M"}),
    "CHF-3M-SWAP-CONVENTIONS": ("Swap", {"FixedCalendar": "ZUB,UK", "FixedFrequency": "Annual", "FixedConvention": "MF", "FixedDayCounter": "30/360", "Index": "CHF-LIBOR-3M"}),
    "CHF-6M-SWAP-CONVENTIONS": ("Swap", {"FixedCalendar": "ZUB,UK", "FixedFrequency": "Annual", "FixedConvention": "MF", "FixedDayCounter": "30/360", "Index": "CHF-LIBOR-6M"}),
    "JPY-OIS-CONVENTIONS": ("OIS", {"SpotLag": "2", "Index": "JPY-TONAR", "FixedDayCounter": "A360", "PaymentLag": "1", "EOM": "false", "FixedFrequency": "Annual", "FixedConvention": "Following", "FixedPaymentConvention": "Following", "Rule": "Backward", "RateCutoff": "1"}),
    "JPY-LIBOR-CONVENTIONS": ("Deposit", {"IndexBased": "true", "Index": "JPY-LIBOR"}),
    "JPY-LIBOR-6M-SWAP-CONVENTIONS": ("Swap", {"FixedCalendar": "JP,UK", "FixedFrequency": "Semiannual", "FixedConvention": "MF", "FixedDayCounter": "A365", "Index": "JPY-LIBOR-6M"}),
    "EUR-USD-FX-CONVENTIONS": ("FX", {"SpotDays": "0", "SourceCurrency": "EUR", "TargetCurrency": "USD", "PointsFactor": "10000", "AdvanceCalendar": "TARGET,US, UK", "SpotRelative": "true"}),
    "USD-GBP-FX-CONVENTIONS": ("FX", {"SpotDays": "0", "SourceCurrency": "USD", "TargetCurrency": "GBP", "PointsFactor": "10000", "AdvanceCalendar": "UK,US", "SpotRelative": "true"}),
    "EUR-USD-XCCY-BASIS-CONVENTIONS": ("CrossCurrencyBasis", {"SettlementDays": "2", "SettlementCalendar": "TARGET,US,UK", "RollConvention": "MF", "FlatIndex": "USD-LIBOR-3M", "SpreadIndex": "EUR-EURIBOR-3M", "IsResettable": "Y", "FlatIndexIsResettable": "Y"}),
    "USD-GBP-XCCY-BASIS-CONVENTIONS": ("CrossCurrencyBasis", {"SettlementDays": "2", "SettlementCalendar": "UK,US", "RollConvention": "MF", "FlatIndex": "USD-LIBOR-3M", "SpreadIndex": "GBP-LIBOR-3M"}),
}


def _source_bytes(path: Path, label: str, expected: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise CurveBuildingRawError(f"{label} must be a regular raw source file")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise CurveBuildingRawError(f"{label} differs from pinned ORE curve source")
    return raw


def _period(raw: str) -> ql.Period:
    pieces = re.findall(r"(\d+)([DWMY])", raw)
    if not pieces or "".join(value + unit for value, unit in pieces) != raw:
        raise CurveBuildingRawError(f"unsupported raw quote tenor {raw!r}")
    periods = []
    for value, unit in pieces:
        periods.append(ql.Period(int(value), {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[unit]))
    result = periods[0]
    for item in periods[1:]:
        result += item
    return result


def _as_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _parse_curve_config(raw: bytes) -> dict[str, ET.Element]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError("invalid raw YieldCurve configuration") from exc
    if root.tag != "CurveConfiguration":
        raise CurveBuildingRawError("CurveConfiguration root is required")
    curves: dict[str, ET.Element] = {}
    for node in root.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("CurveId") or "").strip()
        if not curve_id or curve_id in curves:
            raise CurveBuildingRawError("raw YieldCurve IDs are empty or duplicated")
        curves[curve_id] = node
    return curves


def _validate_curve_recipe(curves: Mapping[str, ET.Element], curve_id: str) -> None:
    node = curves.get(curve_id)
    if node is None:
        raise CurveBuildingRawError(f"raw {curve_id} curve definition is missing")
    currency = curve_id[:3]
    dependency = curve_id if curve_id.endswith("1D") else currency + "1D"
    if (node.findtext("Currency") or "").strip() != currency or (node.findtext("DiscountCurve") or "").strip() != dependency:
        raise CurveBuildingRawError(f"raw {curve_id} currency or discount dependency changed")
    segments = node.findall("./Segments/*")
    expected = _CURVE_RECIPES[curve_id]
    actual = tuple(
        (
            segment.findtext("Type") or "",
            segment.findtext("Conventions") or "",
            tuple((quote.text or "").strip() for quote in segment.findall("./Quotes/Quote")),
        )
        for segment in segments
    )
    expected_tags = tuple("TenorBasis" if convention == "GBP-LIBOR-3M-6M-BASIS-CONVENTIONS" else "Simple" for _, convention, _ in expected)
    if len(segments) != len(expected) or tuple(segment.tag for segment in segments) != expected_tags or actual != expected:
        raise CurveBuildingRawError(f"raw {curve_id} quote recipe differs from the supported source")
    if curve_id == "GBP3M" and any(convention == "GBP-LIBOR-3M-6M-BASIS-CONVENTIONS" for _, convention, _ in expected):
        basis = node.findall("./Segments/TenorBasis")
        if len(basis) != 1 or (basis[0].findtext("ProjectionCurvePay") or "").strip() != "GBP6M" or (basis[0].findtext("ProjectionCurveReceive") or "").strip():
            raise CurveBuildingRawError("raw GBP3M tenor-basis projection mapping changed")
    overrides = tuple(
        (name, (node.findtext(name) or "").strip())
        for name in ("InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter", "Tolerance")
        if node.find(name) is not None
    )
    supported_overrides = {
        "CHF1D": (("InterpolationVariable", "Discount"), ("InterpolationMethod", "LogLinear"), ("YieldCurveDayCounter", "A365"), ("Tolerance", "0.000000000001")),
        "JPY1D": (("InterpolationVariable", "Discount"), ("InterpolationMethod", "LogLinear"), ("YieldCurveDayCounter", "A365"), ("Tolerance", "0.000000000001")),
    }
    if overrides != supported_overrides.get(curve_id, ()):
        raise CurveBuildingRawError(f"raw {curve_id} interpolation override changed")


def _validate_conventions(raw: bytes) -> None:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError("invalid raw conventions XML") from exc
    if root.tag != "Conventions":
        raise CurveBuildingRawError("Conventions root is required")
    for convention_id, (tag, expected) in _CONVENTION_FIELDS.items():
        matches = [node for node in root.iter() if (node.findtext("Id") or "").strip() == convention_id]
        if len(matches) != 1 or matches[0].tag != tag:
            raise CurveBuildingRawError(f"raw {convention_id} convention is missing or duplicated")
        actual = {
            child.tag: (child.text or "").strip()
            for child in matches[0]
            if child.tag != "Id"
        }
        if actual != dict(expected):
            raise CurveBuildingRawError(f"raw {convention_id} convention changed")


def _validate_discount_ratio(curves: Mapping[str, ET.Element]) -> None:
    expected = {
        "EUR-IN-USD": (
            "EUR",
            (
                ("FX Forward", "EUR-USD-FX-CONVENTIONS", ("FXFWD/RATE/EUR/USD/3M", "FXFWD/RATE/EUR/USD/6M", "FXFWD/RATE/EUR/USD/9M", "FXFWD/RATE/EUR/USD/12M"), "USD1D", "FX/RATE/EUR/USD", "", ""),
                ("Cross Currency Basis Swap", "EUR-USD-XCCY-BASIS-CONVENTIONS", _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/", ("2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")), "USD1D", "FX/RATE/EUR/USD", "EUR3M", "USD3M"),
            ),
        ),
        "GBP-IN-USD": (
            "GBP",
            (("Cross Currency Basis Swap", "USD-GBP-XCCY-BASIS-CONVENTIONS", _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/GBP/3M/", ("1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")), "USD1D", "FX/RATE/GBP/USD", "GBP3M", "USD3M"),),
        ),
    }
    for curve_id, (currency, expected_segments) in expected.items():
        node = curves.get(curve_id)
        if node is None or (node.findtext("Currency") or "").strip() != currency or (node.findtext("DiscountCurve") or "").strip():
            raise CurveBuildingRawError(f"raw {curve_id} cross-currency definition changed")
        actual_segments = []
        for segment in node.findall("./Segments/CrossCurrency"):
            actual_segments.append((
                (segment.findtext("Type") or "").strip(),
                (segment.findtext("Conventions") or "").strip(),
                tuple((quote.text or "").strip() for quote in segment.findall("./Quotes/Quote")),
                (segment.findtext("DiscountCurve") or "").strip(),
                (segment.findtext("SpotRate") or "").strip(),
                (segment.findtext("ProjectionCurveDomestic") or "").strip(),
                (segment.findtext("ProjectionCurveForeign") or "").strip(),
            ))
        if tuple(actual_segments) != expected_segments:
            raise CurveBuildingRawError(f"raw {curve_id} cross-currency quote recipe changed")
        if tuple((node.findtext(name) or "").strip() for name in ("InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter", "Tolerance")) != ("Discount", "LogLinear", "A365", "0.000000000001"):
            raise CurveBuildingRawError(f"raw {curve_id} discount interpolation changed")
    ratio = curves.get("GBP-IN-EUR")
    expected_ratio = (
        ("EUR", "EUR1D"),
        ("GBP", "GBP-IN-USD"),
        ("EUR", "EUR-IN-USD"),
    )
    if ratio is None or (ratio.findtext("Currency") or "").strip() != "GBP":
        raise CurveBuildingRawError("raw GBP-IN-EUR discount-ratio definition changed")
    ratio_node = ratio.find("./Segments/DiscountRatio")
    actual_ratio = tuple(
        (child.get("currency", ""), (child.text or "").strip())
        for child in (ratio_node.find("BaseCurve"), ratio_node.find("NumeratorCurve"), ratio_node.find("DenominatorCurve"))
    ) if ratio_node is not None and ratio_node.find("BaseCurve") is not None and ratio_node.find("NumeratorCurve") is not None and ratio_node.find("DenominatorCurve") is not None else ()
    if actual_ratio != expected_ratio or len(ratio.findall("./Segments/*")) != 1:
        raise CurveBuildingRawError("raw GBP-IN-EUR ratio inputs differ from the supported source")


def _quotes(raw: bytes, required: set[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    try:
        lines = raw.decode("utf-8").splitlines()
        for line in lines:
            fields = line.split()
            if len(fields) != 3 or fields[1] not in required:
                continue
            if fields[0] != "20160205" or fields[1] in result:
                raise CurveBuildingRawError(f"duplicate or incorrectly dated raw quote {fields[1]}")
            value = float(fields[2])
            if not math.isfinite(value):
                raise CurveBuildingRawError(f"invalid raw quote {fields[1]}")
            result[fields[1]] = value
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, CurveBuildingRawError):
            raise
        raise CurveBuildingRawError("raw market data is invalid") from exc
    if result.keys() != required:
        missing = sorted(required - result.keys())
        raise CurveBuildingRawError(f"raw market quote set is incomplete: {missing[0] if missing else 'duplicate'}")
    return result


def _required_domestic_quotes(curve_ids: tuple[str, ...]) -> set[str]:
    return {
        key
        for curve_id in curve_ids
        for _, _, keys in _CURVE_RECIPES[curve_id]
        for key in keys
    }


def _check_helpers(curve_id: str, entries: list[tuple[str, float, ql.RateHelper]]) -> tuple[CurveBuildingRawPillar, ...]:
    pillars = []
    for key, quote, helper in entries:
        source_scale = 10000.0 if key.startswith("FXFWD/") else 1.0
        implied = float(helper.impliedQuote()) * source_scale
        residual = float(helper.quoteError()) * source_scale
        if not math.isfinite(implied) or not math.isfinite(residual) or abs(residual) > _RESIDUAL_LIMIT:
            raise CurveBuildingRawError(f"{curve_id} helper failed raw quote repricing at {key}")
        pillars.append(CurveBuildingRawPillar(curve_id, key, quote, _as_date(helper.latestDate()), implied, residual))
    return tuple(pillars)


def _bootstrap(curve_id: str, entries: list[tuple[str, float, ql.RateHelper]]) -> tuple[ql.YieldTermStructure, tuple[CurveBuildingRawPillar, ...]]:
    if not entries:
        raise CurveBuildingRawError(f"{curve_id} has no raw bootstrap helpers")
    curve = ql.PiecewiseLogLinearDiscount(
        ql.Settings.instance().evaluationDate,
        [helper for _, _, helper in entries],
        ql.Actual365Fixed(),
    )
    curve.enableExtrapolation()
    curve.discount(max(helper.latestDate() for _, _, helper in entries))
    pillars = _check_helpers(curve_id, entries)
    dates = sorted({ql.Settings.instance().evaluationDate, *(helper.latestDate() for _, _, helper in entries)})
    frozen = ql.DiscountCurve(dates, [curve.discount(day, True) for day in dates], ql.Actual365Fixed())
    frozen.enableExtrapolation()
    return frozen, pillars


def _deposit(quote: float, tenor: str, index: ql.IborIndex, start_days: int) -> ql.RateHelper:
    period = _period(tenor)
    return ql.DepositRateHelper(
        quote, period, start_days, index.fixingCalendar(), index.businessDayConvention(),
        index.endOfMonth(), index.dayCounter(),
    )


def _domestic_helpers(
    curve_id: str,
    quote_values: Mapping[str, float],
    discount: ql.YieldTermStructure | None,
    projection: ql.YieldTermStructure | None = None,
) -> list[tuple[str, float, ql.RateHelper]]:
    entries: list[tuple[str, float, ql.RateHelper]] = []
    if curve_id == "GBP1D":
        index = ql.Sonia()
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.OISRateHelper(
                0, _period(tenor), quote, index,
                paymentLag=0, paymentConvention=ql.Following,
                paymentFrequency=ql.Annual, paymentCalendar=index.fixingCalendar(),
                lockoutDays=0, rule=ql.DateGeneration.Backward,
                convention=ql.Following, fixedDayCount=ql.Actual365Fixed(),
            )
            entries.append((key, quote, helper))
    elif curve_id == "GBP3M":
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            index = ql.GBPLibor(_period(tenor))
            quote = quote_values[key]
            entries.append((key, quote, _deposit(quote, tenor, index, 0)))
        if "BASIS_SWAP/BASIS_SPREAD/6M/3M/GBP/1Y" in quote_values:
            base_index = ql.GBPLibor(ql.Period(3, ql.Months))
            if discount is None or projection is None:
                raise CurveBuildingRawError("GBP3M tenor basis requires GBP1D discount and GBP6M projection curves")
            pay_index = ql.GBPLibor(ql.Period(6, ql.Months)).clone(ql.YieldTermStructureHandle(projection))
            schedule_calendar = pay_index.fixingCalendar()
            basis_keys = _CURVE_RECIPES[curve_id][1][2]
            for key in basis_keys:
                quote = quote_values[key]
                helper = ql.IborIborBasisSwapRateHelper(
                    ql.QuoteHandle(ql.SimpleQuote(quote)),
                    _period(key.rsplit("/", 1)[1]),
                    0,
                    schedule_calendar,
                    ql.ModifiedFollowing,
                    False,
                    base_index,
                    pay_index,
                    ql.YieldTermStructureHandle(discount),
                    True,
                    rule=ql.DateGeneration.Backward,
                )
                entries.append((key, quote, helper))
    elif curve_id == "GBP6M":
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            index = ql.GBPLibor(_period(tenor))
            quote = quote_values[key]
            entries.append((key, quote, _deposit(quote, tenor, index, 0)))
        index = ql.GBPLibor(ql.Period(6, ql.Months))
        for key in _CURVE_RECIPES[curve_id][1][2]:
            start = key.split("/")[-2]
            months = int(start[:-1]) * (12 if start.endswith("Y") else 1)
            quote = quote_values[key]
            entries.append((key, quote, ql.FraRateHelper(quote, months, index)))
        for key in _CURVE_RECIPES[curve_id][2][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.SwapRateHelper(
                quote, _period(tenor), ql.UnitedKingdom(), ql.Semiannual,
                ql.ModifiedFollowing, ql.Actual365Fixed(), index, ql.QuoteHandle(),
                ql.Period(0, ql.Days), ql.YieldTermStructureHandle(discount),
            )
            entries.append((key, quote, helper))
    elif curve_id == "CHF1D":
        calendar = ql.Switzerland()
        index = ql.OvernightIndex("CHF-TOIS", 1, ql.CHFCurrency(), calendar, ql.Actual360())
        key = _CURVE_RECIPES[curve_id][0][2][0]
        quote = quote_values[key]
        entries.append((key, quote, ql.DepositRateHelper(quote, ql.Period(1, ql.Days), 0, calendar, ql.Following, False, ql.Actual360())))
        for key in _CURVE_RECIPES[curve_id][1][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.OISRateHelper(
                1, _period(tenor), quote, index,
                paymentLag=2, paymentConvention=ql.Following,
                paymentFrequency=ql.Annual, paymentCalendar=calendar,
                lockoutDays=0, rule=ql.DateGeneration.Backward,
                convention=ql.Following, fixedDayCount=ql.Thirty360(ql.Thirty360.BondBasis),
            )
            entries.append((key, quote, helper))
    elif curve_id in {"CHF3M", "CHF6M"}:
        tenor_months = 3 if curve_id == "CHF3M" else 6
        index = ql.CHFLibor(ql.Period(tenor_months, ql.Months))
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            entries.append((key, quote, _deposit(quote, tenor, ql.CHFLibor(_period(tenor)), 2)))
        if curve_id == "CHF6M":
            for key in _CURVE_RECIPES[curve_id][1][2]:
                start = key.split("/")[-2]
                months = int(start[:-1])
                quote = quote_values[key]
                entries.append((key, quote, ql.FraRateHelper(quote, months, index)))
        fixed_calendar = ql.JointCalendar(ql.Switzerland(), ql.UnitedKingdom(), ql.JoinHolidays)
        for key in _CURVE_RECIPES[curve_id][2][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.SwapRateHelper(
                quote, _period(tenor), fixed_calendar, ql.Annual,
                ql.ModifiedFollowing, ql.Thirty360(ql.Thirty360.BondBasis),
                index, ql.QuoteHandle(), ql.Period(0, ql.Days),
                ql.YieldTermStructureHandle(discount),
            )
            entries.append((key, quote, helper))
    elif curve_id == "JPY1D":
        index = ql.Tonar()
        calendar = index.fixingCalendar()
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.OISRateHelper(
                2, _period(tenor), quote, index,
                paymentLag=1, paymentConvention=ql.Following,
                paymentFrequency=ql.Annual, paymentCalendar=calendar,
                lockoutDays=0, rule=ql.DateGeneration.Backward,
                convention=ql.Following, fixedDayCount=ql.Actual360(),
            )
            entries.append((key, quote, helper))
    elif curve_id == "JPY6M":
        index = ql.JPYLibor(ql.Period(6, ql.Months))
        for key in _CURVE_RECIPES[curve_id][0][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            entries.append((key, quote, _deposit(quote, tenor, ql.JPYLibor(_period(tenor)), 2)))
        fixed_calendar = ql.JointCalendar(ql.Japan(), ql.UnitedKingdom(), ql.JoinHolidays)
        for key in _CURVE_RECIPES[curve_id][1][2]:
            tenor = key.rsplit("/", 1)[1]
            quote = quote_values[key]
            helper = ql.SwapRateHelper(
                quote, _period(tenor), fixed_calendar, ql.Semiannual,
                ql.ModifiedFollowing, ql.Actual365Fixed(), index,
                ql.QuoteHandle(), ql.Period(0, ql.Days),
                ql.YieldTermStructureHandle(discount),
            )
            entries.append((key, quote, helper))
    else:
        raise CurveBuildingRawError(f"unsupported raw domestic curve {curve_id}")
    return entries


def _calendar(parts: tuple[str, ...]) -> ql.Calendar:
    calendars = {
        "TARGET": ql.TARGET,
        "UK": ql.UnitedKingdom,
        "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "JP": ql.Japan,
        "ZUB": ql.Switzerland,
    }
    try:
        parsed = [calendars[name]() for name in parts]
    except KeyError as exc:
        raise CurveBuildingRawError(f"unsupported raw calendar {exc.args[0]}") from exc
    if len(parsed) == 1:
        return parsed[0]
    result = parsed[0]
    for calendar in parsed[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result


def _cross_currency_curves(
    quote_values: Mapping[str, float],
    shared_curve_config: Path,
    conventions: Path,
    market_data: Path,
    asof: date,
    domestic: Mapping[str, ql.YieldTermStructure],
) -> tuple[dict[str, ql.YieldTermStructure], tuple[CurveBuildingRawPillar, ...]]:
    usd = build_exposure_usd_closure(ExposureUsdSources(shared_curve_config, conventions, market_data, asof))
    eur = build_exposure_eur_closure(ExposureEurSources(shared_curve_config, conventions, market_data, asof))
    if usd.asof != asof or eur.asof != asof:
        raise CurveBuildingRawError("verified USD/EUR prerequisite asof does not match CurveBuilding source")
    usd3m_index = ql.USDLibor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(usd.usd3m))
    eur3m_index = ql.Euribor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(eur.eur3m))
    gbp3m_index = ql.GBPLibor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(domestic["GBP3M"]))

    eur_helpers: list[tuple[str, float, ql.RateHelper]] = []
    eur_spot = ql.QuoteHandle(ql.SimpleQuote(quote_values["FX/RATE/EUR/USD"]))
    eur_fx_calendar = _calendar(("TARGET", "US", "UK"))
    for tenor in ("3M", "6M", "9M", "12M"):
        key = f"FXFWD/RATE/EUR/USD/{tenor}"
        quote = quote_values[key]
        helper = ql.FxSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote / 10000.0)), eur_spot,
            _period(tenor), 0, eur_fx_calendar, ql.Following, False, False,
            ql.YieldTermStructureHandle(usd.usd1d),
        )
        eur_helpers.append((key, quote, helper))
    eur_basis_calendar = _calendar(("TARGET", "US", "UK"))
    eur_basis_keys = _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/", ("2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y"))
    for key in eur_basis_keys:
        quote = quote_values[key]
        helper = ql.MtMCrossCurrencyBasisSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote)), _period(key.rsplit("/", 1)[1]),
            2, eur_basis_calendar, ql.ModifiedFollowing, False,
            eur3m_index, usd3m_index, ql.YieldTermStructureHandle(usd.usd1d),
            False, True, False,
        )
        eur_helpers.append((key, quote, helper))
    eur_in_usd, eur_pillars = _bootstrap("EUR-IN-USD", eur_helpers)

    gbp_helpers: list[tuple[str, float, ql.RateHelper]] = []
    gbp_calendar = _calendar(("UK", "US"))
    gbp_basis_keys = _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/GBP/3M/", ("1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y"))
    for key in gbp_basis_keys:
        quote = quote_values[key]
        helper = ql.ConstNotionalCrossCurrencyBasisSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote)), _period(key.rsplit("/", 1)[1]),
            2, gbp_calendar, ql.ModifiedFollowing, False,
            gbp3m_index, usd3m_index, ql.YieldTermStructureHandle(usd.usd1d),
            False, True,
        )
        gbp_helpers.append((key, quote, helper))
    gbp_in_usd, gbp_pillars = _bootstrap("GBP-IN-USD", gbp_helpers)

    dates = {ql.Date(asof.day, asof.month, asof.year)}
    for curve in (eur.eur1d, eur_in_usd, gbp_in_usd):
        dates.update(curve.dates())
    ordered_dates = sorted(dates)
    ratio_values = [
        eur.eur1d.discount(day, True)
        * gbp_in_usd.discount(day, True)
        / eur_in_usd.discount(day, True)
        for day in ordered_dates
    ]
    ratio_curve = ql.DiscountCurve(ordered_dates, ratio_values, ql.Actual365Fixed())
    ratio_curve.enableExtrapolation()
    return {
        "EUR-IN-USD": eur_in_usd,
        "GBP-IN-USD": gbp_in_usd,
        "GBP-IN-EUR": ratio_curve,
    }, eur_pillars + gbp_pillars


def _build_in_process(sources: CurveBuildingRawSources) -> CurveBuildingRawClosure:
    if sources.asof != _ASOF:
        raise CurveBuildingRawError("only pinned 2016-02-05 CurveBuilding market data is supported")
    if sources.curve_config.is_symlink() or not sources.curve_config.is_file():
        raise CurveBuildingRawError("curveConfigFile must be a regular raw source file")
    curve_config_raw = sources.curve_config.read_bytes()
    curve_config_hash = sha256(curve_config_raw).hexdigest()
    if curve_config_hash == _DISCOUNT_RATIO_CONFIG_SHA256:
        recipe = "discount-ratio"
        domestic_ids = ("GBP1D", "GBP6M", "GBP3M")
    elif curve_config_hash == _SHARED_CURVE_CONFIG_SHA256:
        recipe = "consistency-ois"
        domestic_ids = ("GBP1D", "GBP6M", "GBP3M", "CHF1D", "CHF3M", "CHF6M", "JPY1D", "JPY6M")
    else:
        raise CurveBuildingRawError("curveConfigFile differs from both pinned raw CurveBuilding recipes")
    shared_curve_config_raw = _source_bytes(sources.shared_curve_config, "shared curveconfig.xml", _SHARED_CURVE_CONFIG_SHA256)
    conventions_raw = _source_bytes(sources.conventions, "conventionsFile", _CONVENTIONS_SHA256)
    market_raw = _source_bytes(sources.market_data, "marketDataFile", _MARKET_SHA256)
    _validate_conventions(conventions_raw)
    curves = _parse_curve_config(curve_config_raw)
    shared_curves = _parse_curve_config(shared_curve_config_raw)
    for curve_id in domestic_ids:
        _validate_curve_recipe(curves, curve_id)
        _validate_curve_recipe(shared_curves, curve_id)
    if recipe == "discount-ratio":
        _validate_discount_ratio(curves)
    required = _required_domestic_quotes(domestic_ids)
    if recipe == "discount-ratio":
        required.update({"FX/RATE/EUR/USD"})
        required.update(_series("FXFWD/RATE/EUR/USD/", ("3M", "6M", "9M", "12M")))
        required.update(_series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/", ("2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")))
        required.update(_series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/GBP/3M/", ("1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")))
    quote_values = _quotes(market_raw, required)

    ql.Settings.instance().evaluationDate = ql.Date(5, ql.February, 2016)
    ql.IborCoupon.createAtParCoupons()
    curves_built: dict[str, ql.YieldTermStructure] = {}
    pillars: list[CurveBuildingRawPillar] = []
    for curve_id in domestic_ids:
        discount_id = None if curve_id.endswith("1D") else curve_id[:3] + "1D"
        discount = curves_built.get(discount_id) if discount_id else None
        projection = curves_built.get("GBP6M") if curve_id == "GBP3M" else None
        entries = _domestic_helpers(curve_id, quote_values, discount, projection)
        curve, curve_pillars = _bootstrap(curve_id, entries)
        curves_built[curve_id] = curve
        pillars.extend(curve_pillars)
    if recipe == "discount-ratio":
        cross_curves, cross_pillars = _cross_currency_curves(
            quote_values, sources.shared_curve_config, sources.conventions,
            sources.market_data, sources.asof, curves_built,
        )
        curves_built.update(cross_curves)
        pillars.extend(cross_pillars)

    node_data = []
    for curve_id, curve in curves_built.items():
        nodes = tuple((_as_date(day), float(value)) for day, value in zip(curve.dates(), curve.discounts()))
        node_data.append((curve_id, nodes))
    hashes = [
        ("curveConfigFile", curve_config_hash),
        ("sharedCurveConfigFile", sha256(shared_curve_config_raw).hexdigest()),
        ("conventionsFile", sha256(conventions_raw).hexdigest()),
        ("marketDataFile", sha256(market_raw).hexdigest()),
    ]
    return CurveBuildingRawClosure(sources.asof, tuple(node_data), tuple(pillars), tuple(hashes), recipe)


def build_curvebuilding_raw_curves(sources: CurveBuildingRawSources) -> CurveBuildingRawClosure:
    """Build pinned GBP/CHF/JPY recipes or the EUR/GBP discount-ratio branch.

    The worker isolates QuantLib global settings and returns only frozen curve
    nodes plus the helper quote repricing evidence.
    """
    request = json.dumps({
        "curve_config": str(sources.curve_config.resolve()),
        "shared_curve_config": str(sources.shared_curve_config.resolve()),
        "conventions": str(sources.conventions.resolve()),
        "market_data": str(sources.market_data.resolve()),
        "asof": sources.asof.isoformat(),
    })
    completed = subprocess.run(
        [sys.executable, "-m", "ingot.market_builders.curvebuilding_raw", "--worker"],
        input=request, text=True, capture_output=True, timeout=90, check=False,
    )
    if completed.returncode:
        raise CurveBuildingRawError(completed.stderr.strip() or "raw CurveBuilding worker failed")
    try:
        data = json.loads(completed.stdout)
        pillars = tuple(
            CurveBuildingRawPillar(
                row["curve_id"], row["quote_key"], row["quote"],
                date.fromisoformat(row["maturity"]), row["implied_quote"], row["residual"],
            )
            for row in data["pillars"]
        )
        nodes = tuple(
            (curve_id, tuple((date.fromisoformat(day), value) for day, value in points))
            for curve_id, points in data["curve_nodes"]
        )
        return CurveBuildingRawClosure(
            date.fromisoformat(data["asof"]), nodes, pillars,
            tuple(tuple(item) for item in data["source_sha256"]), data["recipe"],
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CurveBuildingRawError("raw CurveBuilding worker returned an invalid closure") from exc


def _worker() -> None:
    data = json.load(sys.stdin)
    sources = CurveBuildingRawSources(
        Path(data["curve_config"]), Path(data["shared_curve_config"]),
        Path(data["conventions"]), Path(data["market_data"]), date.fromisoformat(data["asof"]),
    )
    result = _build_in_process(sources)
    print(json.dumps({
        "asof": result.asof.isoformat(),
        "recipe": result.recipe,
        "curve_nodes": [
            (curve_id, [(day.isoformat(), value) for day, value in values])
            for curve_id, values in result.curve_nodes
        ],
        "pillars": [
            {
                "curve_id": pillar.curve_id,
                "quote_key": pillar.quote_key,
                "quote": pillar.quote,
                "maturity": pillar.maturity.isoformat(),
                "implied_quote": pillar.implied_quote,
                "residual": pillar.residual,
            }
            for pillar in result.pillars
        ],
        "source_sha256": result.source_sha256,
    }))


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    try:
        _worker()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None


__all__ = [
    "CurveBuildingRawError",
    "CurveBuildingRawSources",
    "CurveBuildingRawPillar",
    "CurveBuildingRawClosure",
    "ORE_SOURCE_COMMIT",
    "build_curvebuilding_raw_curves",
]
