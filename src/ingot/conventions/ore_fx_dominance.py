"""FX spot duplicate orientation from OREData's fxDominance registry."""

# The convention is not lexicographic. Metals precede currencies and JPY
# follows unknown currencies except for its explicit following entries.
_DOMINANCE = (
    "XAU", "XAG", "XPT", "XPD", "EUR", "GBP", "AUD", "NZD", "USD", "CAD",
    "CHF", "ZAR", "MYR", "SGD", "DKK", "NOK", "SEK", "HKD", "THB", "TWD",
    "MXN", "CNY", "CNH", "JPY", "IDR", "KRW",
)
_RANK = {currency: position for position, currency in enumerate(_DOMINANCE)}


def dominant_fx_unit_currency(unit: str, counter: str) -> str:
    """Preferred unit currency for this input order, as in native ORE."""
    if unit == counter:
        return unit
    a, b = _RANK.get(unit), _RANK.get(counter)
    if a is not None and b is not None:
        return unit if a < b else counter
    if a is None and b is None:
        return unit
    if unit == "JPY":
        return counter
    if counter == "JPY":
        return unit
    return unit if a is not None else counter
