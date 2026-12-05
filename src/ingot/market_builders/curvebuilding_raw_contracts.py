"""Source contracts, pinned recipes, and shared bootstrap primitives for CurveBuilding."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql


def _series(prefix: str, tenors: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(prefix + tenor for tenor in tenors)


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
