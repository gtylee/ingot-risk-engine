"""Resolved cash-settled European FX option terms."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite


@dataclass(frozen=True, slots=True)
class FxOptionContract:
    """An option on bought currency quoted in units of sold currency."""

    trade_id: str
    expiry: date
    option_type: str
    bought_currency: str
    bought_amount: float
    sold_currency: str
    sold_amount: float
    position: int = 1

    def __post_init__(self) -> None:
        if (not isinstance(self.trade_id, str) or not self.trade_id.strip()
                or isinstance(self.expiry, datetime) or not isinstance(self.expiry, date)):
            raise ValueError("FX option needs a trade ID and calendar expiry")
        option = self.option_type.strip().title() if isinstance(self.option_type, str) else ""
        bought, sold = self.bought_currency.strip().upper(), self.sold_currency.strip().upper()
        if (option not in {"Call", "Put"} or len(bought) != 3 or len(sold) != 3
                or not bought.isalpha() or not sold.isalpha() or bought == sold):
            raise ValueError("FX option type and distinct currency codes are required")
        for name in ("bought_amount", "sold_amount"):
            amount = getattr(self, name)
            if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not isfinite(amount) or amount <= 0:
                raise ValueError("FX option currency amounts must be positive and finite")
        if isinstance(self.position, bool) or self.position not in {-1, 1}:
            raise ValueError("FX option position must be long or short")
        object.__setattr__(self, "option_type", option)
        object.__setattr__(self, "bought_currency", bought)
        object.__setattr__(self, "sold_currency", sold)

    @property
    def strike(self) -> float:
        """Strike in sold currency per one unit of bought currency."""
        return float(self.sold_amount) / float(self.bought_amount)
