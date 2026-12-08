"""Explicitly oriented native spot quote for deterministic FX forward risk."""
from dataclasses import dataclass
from datetime import date

from ingot.domain.validation import _currency, _date, _positive, _text
from ingot.risk_factors.types import QuoteKey, RiskFactorDefinition, RiskFactorKey


@dataclass(frozen=True, slots=True)
class FxSpotQuote:
    """Observed quote currency per one base currency, not an unoriented pair."""

    base_currency: str
    quote_currency: str
    rate: float
    provenance: str
    asof: date

    def __post_init__(self) -> None:
        for name in ("base_currency", "quote_currency"):
            object.__setattr__(self, name, _currency(getattr(self, name), name))
        if self.base_currency == self.quote_currency:
            raise ValueError("spot currencies must differ")
        _positive(self.rate, "spot rate")
        _date(self.asof, "spot asof")
        object.__setattr__(self, "provenance", _text(self.provenance, "spot provenance"))

    @property
    def definition(self) -> RiskFactorDefinition:
        pair = f"{self.base_currency}/{self.quote_currency}"
        return RiskFactorDefinition(
            RiskFactorKey("FX_SPOT", pair), "spot_fx",
            f"{self.quote_currency}_per_{self.base_currency}", self.quote_currency,
            "fx_spot", QuoteKey(f"FX/{pair}"),
        )
