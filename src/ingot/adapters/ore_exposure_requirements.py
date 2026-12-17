"""Resolve the actual trade/source requirements of a market assembly."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError


SUPPORTED_MARKET_PRODUCTS = frozenset({
    "Swap", "ForwardRateAgreement", "FxForward", "FxOption", "CapFloor",
    "Swaption", "CallableSwap", "EquityForward", "EquityOption",
})


def _currency(value: str) -> str:
    result = value.strip().upper()
    if len(result) != 3 or not result.isascii() or not result.isalpha():
        raise ExposureMarketAssemblyError(f"invalid source currency {value!r}")
    return result


@dataclass(frozen=True, slots=True)
class ExposurePortfolioRequirements:
    currencies: frozenset[str]
    indexes: frozenset[str]
    pairs: frozenset[str]
    option_pairs: frozenset[str]
    kinds: frozenset[str]
    cross_currency_swap: bool


def portfolio_market_requirements(portfolio: Path, base_currency: str, *,
                                  trade_ids: tuple[str, ...] | None = None) -> ExposurePortfolioRequirements:
    """Read source product families and market currencies, never the filename."""
    base = _currency(base_currency)
    root = ET.fromstring(portfolio.read_bytes())
    if root.tag != "Portfolio":
        raise ExposureMarketAssemblyError("Portfolio root is required")
    currencies, indexes, pairs, option_pairs, kinds, ids = set(), set(), set(), set(), set(), set()
    selected = None if trade_ids is None else frozenset(trade_ids)
    if selected is not None and (not selected or len(selected) != len(trade_ids)):
        raise ExposureMarketAssemblyError("selected trades must be nonempty and unique")
    cross_currency_swap = False
    for trade in root.findall("./Trade"):
        identifier = (trade.get("id") or "").strip()
        if not identifier or identifier in ids:
            raise ExposureMarketAssemblyError("empty or duplicate source trade id")
        ids.add(identifier)
        if selected is not None and identifier not in selected:
            continue
        kind = (trade.findtext("TradeType") or "").strip()
        if kind not in SUPPORTED_MARKET_PRODUCTS:
            raise ExposureMarketAssemblyError(f"unsupported market product type {kind!r}")
        kinds.add(kind)
        trade_currencies = {_currency(node.text or "") for node in trade.iter("Currency")
                            if (node.text or "").strip()}
        currencies.update(trade_currencies)
        indexes.update((node.text or "").strip() for node in trade.iter("Index")
                       if (node.text or "").strip())
        if kind == "Swap" and len(trade_currencies) > 1:
            if len(trade_currencies) != 2:
                raise ExposureMarketAssemblyError("multi-currency Swap has more than two currencies")
            cross_currency_swap = True
            pairs.add("".join(sorted(trade_currencies)))
        if kind in {"FxForward", "FxOption"}:
            data = trade.find(f"./{kind}Data")
            if data is None:
                raise ExposureMarketAssemblyError(f"{kind} data is missing")
            bought = _currency(data.findtext("BoughtCurrency", ""))
            sold = _currency(data.findtext("SoldCurrency", ""))
            if bought == sold:
                raise ExposureMarketAssemblyError(f"{kind} has invalid currency pair")
            currencies.update((bought, sold))
            pairs.add(bought + sold)
            if kind == "FxOption":
                option_pairs.add(bought + sold)
    if selected is not None and not selected <= ids:
        raise ExposureMarketAssemblyError("selected trades are missing from the source portfolio")
    if not kinds or not currencies:
        raise ExposureMarketAssemblyError("Portfolio has no supported trades or currencies")
    # Source report conversion is independent of which products use FX.
    pairs.update(base + ccy for ccy in currencies if ccy != base)
    return ExposurePortfolioRequirements(frozenset(currencies), frozenset(indexes),
                                         frozenset(pairs), frozenset(option_pairs),
                                         frozenset(kinds), cross_currency_swap)


def selected_pair_key(mapping, pair: str) -> str | None:
    """Return an explicitly selected orientation, never invent a quote pair."""
    if pair in mapping:
        return pair
    inverse = pair[3:] + pair[:3]
    return inverse if inverse in mapping else None
