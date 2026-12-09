"""Pinned native ORE term and overnight index family registry.

Only this registry owns normative family-specific QuantLib constructor data;
index resolution and explicitly configured overrides remain in indices.py.
"""
from __future__ import annotations

from typing import Callable

import QuantLib as ql


IndexFactory = Callable[[ql.YieldTermStructureHandle], ql.IborIndex]


# Native ORE indexparser.cpp routes these families to the corresponding
# QuantLib constructors. Unlike the older five-ccy list, additional standard
# families are admitted through their actual constructors, not guessed lags.
_DIRECT_TERM = {
    "AUD-BBSW": "Bbsw", "AUD-LIBOR": "AUDLibor",
    "EUR-EURIBOR365": "Euribor365", "EUR-LIBOR": "EURLibor",
    "CAD-CDOR": "Cdor", "CAD-LIBOR": "CADLibor",
    "CNY-SHIBOR": "Shibor", "JPY-TIBOR": "Tibor", "SEK-LIBOR": "SEKLibor",
    "DKK-LIBOR": "DKKLibor", "PLN-WIBOR": "Wibor",
    "ZAR-JIBAR": "Jibar", "RON-ROBOR": "Robor",
}
# Exact QuantExt constructor fields from the pinned headers (family name,
# settlement, QL calendar, day counter, roll, EOM). Do not substitute the
# similarly named modern QL Bkbm/Nibor where their conventions differ.
_EXT_TERM = {
    "NZD-BKBM": ("NZD-BKBM", 2, "NZD", "ACT/ACT", "MF", False),
    "NOK-NIBOR": ("NOK-NIBOR", 2, "NOK", "ACT/360", "MF", False),
    "SGD-SIBOR": ("SGD-SIBOR", 2, "SGD", "ACT/365F", "MF", False),
    "SGD-SOR": ("SGD-SOR", 2, "SGD", "ACT/365F", "MF", False),
    "HKD-HIBOR": ("HKD-HIBOR", 0, "HKD", "ACT/365F", "MF", False),
}


_TERM_TENORS = {
    "EUR-EURIBOR": frozenset({"1W", "1M", "2M", "3M", "4M", "5M", "6M",
                               "7M", "8M", "9M", "10M", "11M", "12M", "1Y"}),
    "GBP-LIBOR": frozenset({"1W", "2W", "1M", "2M", "3M", "6M", "9M", "12M"}),
    "USD-LIBOR": frozenset({"1W", "1M", "2M", "3M", "6M", "12M"}),
    "CHF-LIBOR": frozenset({"1W", "2W", "3W", "1M", "2M", "3M", "6M", "12M"}),
    "JPY-LIBOR": frozenset({"1W", "1M", "2M", "3M", "6M", "12M"}),
    "SEK-STIBOR": frozenset({"1W", "1M", "2M", "3M", "6M", "12M"}),
    "RUB-MOSPRIME": frozenset({"1W", "1M", "2M", "3M", "6M", "12M"}),
}
_OVERNIGHT_FACTORIES: dict[str, IndexFactory] = {
    "EUR-EONIA": lambda handle: ql.Eonia(handle),
    "EUR-ESTER": lambda handle: ql.Estr(handle),
    "EUR-ESTR": lambda handle: ql.Estr(handle),
    "GBP-SONIA": lambda handle: ql.Sonia(handle),
    "USD-SOFR": lambda handle: ql.Sofr(handle),
    "USD-FEDFUNDS": lambda handle: ql.FedFunds(handle),
    # QuantExt PrimeIndex: zero settlement, Federal Reserve calendar, ACT/360.
    "USD-PRIME": lambda handle: ql.OvernightIndex(
        "Prime", 0, ql.USDCurrency(), ql.UnitedStates(ql.UnitedStates.FederalReserve),
        ql.Actual360(), handle,
    ),
    # Pinned QuantExt CHFTois: one settlement day, Switzerland, Actual/360.
    "CHF-TOIS": lambda handle: ql.OvernightIndex(
        "CHF-TOIS", 1, ql.CHFCurrency(), ql.Switzerland(), ql.Actual360(), handle,
    ),
    # ORE's index parser maps JPY-TONAR to QuantLib::Tonar.
    "JPY-TONAR": lambda handle: ql.Tonar(handle),
    "AUD-AONIA": lambda handle: ql.Aonia(handle),
    # ORE indexparser.cpp: native QuantLib Nzocr and QuantExt HKDHonia.
    "NZD-OCR": lambda handle: ql.Nzocr(handle),
    "HKD-HONIA": lambda handle: ql.OvernightIndex(
        "HKDHonia", 0, ql.HKDCurrency(), ql.HongKong(), ql.Actual365Fixed(), handle),
    # Pinned QuantExt corra.hpp, chfsaron.hpp and sora.hpp.
    "CAD-CORRA": lambda handle: ql.OvernightIndex(
        "CORRA", 0, ql.CADCurrency(), ql.Canada(), ql.Actual365Fixed(), handle),
    "CHF-SARON": lambda handle: ql.OvernightIndex(
        "CHF-SARON", 0, ql.CHFCurrency(), ql.Switzerland(), ql.Actual360(), handle),
    "SGD-SORA": lambda handle: ql.OvernightIndex(
        "SGD-SORA", 0, ql.SGDCurrency(), ql.Singapore(), ql.Actual365Fixed(), handle),
}
