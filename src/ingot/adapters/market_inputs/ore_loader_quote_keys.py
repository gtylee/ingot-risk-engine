"""Pinned ORE CSV-loader quote-name grammar for the represented inventories."""
from __future__ import annotations

from math import isfinite
import re

from ingot.adapters.market_inputs.ore_market_csv import _date
from ingot.conventions.daycounts import day_counter


_ALIAS = "CDS_INDEX/BASE_CORRELATION/"
_VOLS = frozenset({"RATE_LNVOL", "RATE_NVOL", "RATE_SLNVOL"})
_PERIOD = re.compile(r"(?:[+-]?[0-9]+[DdWwMmYy])+")
_COORD = re.compile(r"[A-Za-z0-9_+.*:()-]+")
_KINDS = {
    "ZERO": {"RATE", "YIELD_SPREAD"}, "DISCOUNT": {"RATE", "RATIO"},
    "MM": {"RATE"}, "MM_FUTURE": {"PRICE", "RATE"}, "OI_FUTURE": {"PRICE", "RATE"},
    "FRA": {"RATE"}, "IMM_FRA": {"RATE"}, "IR_SWAP": {"RATE"},
    "BASIS_SWAP": {"BASIS_SPREAD", "RATE"}, "BMA_SWAP": {"RATIO"},
    "CC_BASIS_SWAP": {"BASIS_SPREAD"}, "CC_FIX_FLOAT_SWAP": {"RATE"},
    "CDS": {"CREDIT_SPREAD", "PRICE", "UPFRONT"}, "HAZARD_RATE": {"RATE"},
    "RECOVERY_RATE": {"RATE"}, "ASSUMED_RECOVERY_RATE": {"RATE"},
    "BOND": {"PRICE", "YIELD_SPREAD", "RATE"}, "BOND_FUTURE": {"PRICE"},
    "CPR": {"RATE"}, "CAPFLOOR": {*_VOLS, "SHIFT"},
    "SWAPTION": {*_VOLS, "SHIFT"}, "FX": {"RATE"}, "FXFWD": {"RATE"},
    "FX_OPTION": {"RATE_LNVOL", "RATE_GVOL"}, "INDEX_CDS_OPTION": {"RATE_LNVOL", "RATE_GVOL"},
    "INDEX_CDS_TRANCHE": {"BASE_CORRELATION"},
    "SEASONALITY": {"RATE"}, "ZC_INFLATIONSWAP": {"RATE"}, "YY_INFLATIONSWAP": {"RATE"},
    "ZC_INFLATIONCAPFLOOR": {*_VOLS, "PRICE", "SHIFT"},
    "YY_INFLATIONCAPFLOOR": {*_VOLS, "PRICE", "SHIFT"},
    "EQUITY": {"PRICE"}, "EQUITY_FWD": {"PRICE"}, "EQUITY_DIVIDEND": {"RATE"},
    "EQUITY_OPTION": {"RATE_LNVOL", "RATE_GVOL", "PRICE"},
    "COMMODITY": {"PRICE"}, "COMMODITY_FWD": {"PRICE"},
    "COMMODITY_OPTION": {*_VOLS, "PRICE", "SHIFT"},
}


def canonical_quote_name(name: str) -> str:
    """ORE MarketDatum's one supported deprecated identity rewrite."""
    return "INDEX_CDS_TRANCHE/BASE_CORRELATION/" + name[len(_ALIAS):] if name.startswith(_ALIAS) else name


def quote_selector(name: str) -> str:
    result = name
    family, kind, *coords = result.split("/") if result.count("/") >= 2 else ("", "")
    if (not coords or kind not in _KINDS.get(family, ())
            or any(_COORD.fullmatch(value) is None for value in coords)):
        raise ValueError(f"unrepresented ORE loader quote selector {name!r}")
    if "*" not in result:
        validate_quote_name(result)
    return result


def _period(value: str) -> bool:
    return _PERIOD.fullmatch(value) is not None


def _expiry(value: str) -> bool:
    if _period(value):
        return True
    try:
        return 1901 <= _date(value).year <= 2199
    except ValueError:
        return False


def _finite(value: str) -> bool:
    try:
        return isfinite(float(value))
    except (ValueError, OverflowError):
        return False


def _ccy(value: str) -> bool:
    return len(value) == 3 and value.isascii() and value.isalpha() and value.isupper()


def _strike(values: list[str]) -> bool:
    if values and values[-1] in {"C", "P"}:
        values = values[:-1]
    return (len(values) == 1 and (values[0] in {"ATM", "ATMF"} or _finite(values[0]))
            or len(values) == 2 and values[0] == "ATM" and values[1] in {"AtmSpot", "AtmFwd"})


def _shape(family: str, kind: str, coords: list[str]) -> bool:
    n = len(coords)
    if family == "FX":
        return n == 2 and all(map(_ccy, coords))
    if family == "FXFWD":
        return n == 3 and all(map(_ccy, coords[:2])) and (_expiry(coords[-1]) or coords[-1] in {"ON", "TN", "SN"})
    if family == "FX_OPTION":
        return n == 4 and all(map(_ccy, coords[:2])) and _period(coords[2]) and coords[-1] == "ATM"
    if family in {"EQUITY", "COMMODITY"}:
        return n == 2 and _ccy(coords[1])
    if family in {"EQUITY_FWD", "EQUITY_DIVIDEND", "COMMODITY_FWD"}:
        return (n == 3 and _ccy(coords[1]) and (_expiry(coords[-1])
                or family == "COMMODITY_FWD" and coords[-1] in {"ON", "TN", "SN"}))
    if family in {"EQUITY_OPTION", "COMMODITY_OPTION"}:
        if kind == "SHIFT":
            return family == "COMMODITY_OPTION" and n == 1
        if family == "COMMODITY_OPTION" and coords[-1:] == ["AtmFwd"] and n == 5:
            return _ccy(coords[1]) and _expiry(coords[2]) and _strike(coords[3:])
        return n >= 4 and _ccy(coords[1]) and _expiry(coords[2]) and _strike(coords[3:])
    if family == "ZERO":
        if n != 4 or not _ccy(coords[0]) or not _expiry(coords[-1]):
            return False
        day_counter(coords[2])
        return True
    if family == "DISCOUNT":
        return n == 3 and _ccy(coords[0]) and _expiry(coords[-1])
    if family in {"MM", "FRA", "IR_SWAP", "BMA_SWAP"}:
        if not coords or not _ccy(coords[0]):
            return False
        tails = {"MM": {3, 4}, "FRA": {3}, "IR_SWAP": {4, 5}, "BMA_SWAP": {3}}
        axes = coords[-3:] if family == "IR_SWAP" else coords[-2:]
        return n in tails[family] and all(map(_period, axes))
    if family in {"IMM_FRA", "MM_FUTURE", "OI_FUTURE"}:
        return n == (3 if family == "IMM_FRA" else 4) and _ccy(coords[0])
    if family == "BASIS_SWAP":
        return n in {4, 5} and _period(coords[0]) and _period(coords[1]) and _ccy(coords[2]) and _period(coords[-1])
    if family in {"CC_BASIS_SWAP", "CC_FIX_FLOAT_SWAP"}:
        return n == 5 and _ccy(coords[0]) and _ccy(coords[2]) and all(map(_period, coords[1::2] + coords[-1:]))
    if family in {"CDS", "HAZARD_RATE"}:
        return n in ({4, 5, 6} if family == "CDS" else {4, 5}) and _ccy(coords[2]) and _period(coords[-1])
    if family in {"BOND", "CPR", "BOND_FUTURE"}:
        return n == 1
    if family in {"RECOVERY_RATE", "ASSUMED_RECOVERY_RATE"}:
        return n == 1 or n in {3, 4} and _ccy(coords[2])
    if family == "CAPFLOOR":
        if kind == "SHIFT":
            return n in {2, 3} and _ccy(coords[0]) and _period(coords[-1])
        return (n in {6, 7} and _ccy(coords[0]) and _period(coords[-5]) and _period(coords[-4])
                and all(value in {"0", "1"} for value in coords[-3:-1]) and _finite(coords[-1]))
    if family == "SWAPTION":
        if kind == "SHIFT":
            return n in {2, 3} and _period(coords[-1])
        return n in {4, 5} and coords[-1] == "ATM" and all(map(_period, coords[-3:-1]))
    if family == "INDEX_CDS_OPTION":
        return n == 2 and _expiry(coords[-1])
    if family == "INDEX_CDS_TRANCHE":
        return n == 3 and _period(coords[1]) and _finite(coords[2])
    if family in {"YY_INFLATIONSWAP", "ZC_INFLATIONSWAP"}:
        return n == 2 and _period(coords[-1])
    if family in {"YY_INFLATIONCAPFLOOR", "ZC_INFLATIONCAPFLOOR"}:
        return n == 4 and _period(coords[1]) and coords[2] in {"C", "F"} and _finite(coords[3])
    if family == "SEASONALITY":
        return n == 3 and coords[0] in {"MULT", "ADD"} and coords[2] in {
            "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
        }
    return False


def validate_quote_name(name: str) -> None:
    family, kind, *coords = name.split("/") if name.count("/") >= 2 else ("", "")
    if (not coords or kind not in _KINDS.get(family, ()) or "*" in name
            or any(_COORD.fullmatch(value) is None for value in coords) or not _shape(family, kind, coords)):
        raise ValueError(f"unrepresented ORE loader quote name {name!r}")
