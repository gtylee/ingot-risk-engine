"""Typed future, advance-settled term-index FRA contract."""
from dataclasses import dataclass
from datetime import date

from ingot.domain.validation import _currency, _date, _finite, _positive, _text


@dataclass(frozen=True, slots=True)
class AdvanceFraContract:
    """A FRA whose payoff settles at the index value date.

    The named index determines fixing, maturity and accrual conventions. Only
    standard future index periods are supported by this deterministic slice.
    """

    trade_id: str
    currency: str
    index: str
    notional: float
    strike: float
    long: bool
    start: date
    end: date

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade ID"))
        object.__setattr__(self, "currency", _currency(self.currency, "currency"))
        object.__setattr__(self, "index", _text(self.index, "index", upper=True))
        _positive(self.notional, "notional")
        _finite(self.strike, "strike")
        _date(self.start, "start")
        _date(self.end, "end")
        if type(self.long) is not bool or self.end <= self.start:
            raise ValueError("FRA needs a direction and increasing accrual dates")
        if not self.index.startswith(self.currency + "-"):
            raise ValueError("FRA index currency differs from trade currency")
