"""Explicit flat asof optionlet volatility, not a cap premium or stripping quote."""
from dataclasses import dataclass
from datetime import date

from ingot.domain.validation import _date, _finite, _positive, _text
from ingot.risk_factors.types import QuoteKey, RiskFactorDefinition, RiskFactorKey


@dataclass(frozen=True, slots=True)
class FlatOptionletVolQuote:
    """One observed annualized model volatility, held flat across optionlets.

    Normal is an absolute decimal rate per sqrt(year); shifted lognormal is
    relative decimal volatility per sqrt(year). Shift is explicit and frozen.
    """

    source_id: str
    index: str
    asof: date
    volatility: float
    model: str
    day_count: str
    displacement: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", _text(self.source_id, "volatility source ID"))
        index = _text(self.index, "volatility index", upper=True)
        if len(index.split("-")[0]) != 3 or "-" not in index:
            raise ValueError("volatility quote requires a named index")
        object.__setattr__(self, "index", index)
        _date(self.asof, "volatility asof")
        _positive(self.volatility, "flat optionlet volatility")
        _finite(self.displacement, "displacement")
        if self.model not in {"normal", "shifted_lognormal"}:
            raise ValueError("volatility model must be normal or shifted_lognormal")
        if (self.displacement < 0 or self.model == "normal" and self.displacement != 0):
            raise ValueError("nonnegative Black displacement only; normal has no shift")
        if self.day_count not in {"A360", "A365F"}:
            raise ValueError("optionlet volatility clock must explicitly be A360 or A365F")

    @property
    def definition(self) -> RiskFactorDefinition:
        return RiskFactorDefinition(
            RiskFactorKey("OPTIONLET_VOLATILITY", self.index, {"surface": self.source_id}),
            f"flat_{self.model}_optionlet_volatility",
            ("decimal_rate_per_sqrt_year" if self.model == "normal"
             else "decimal_volatility_per_sqrt_year"),
            self.index.split("-")[0], "optionlet_volatility", QuoteKey(f"OPTIONLET/{self.source_id}"),
        )

    def time(self, fixing: date) -> float:
        if type(fixing) is not date or fixing <= self.asof:
            raise ValueError("optionlet volatility time requires a future fixing date")
        return (fixing - self.asof).days / (360.0 if self.day_count == "A360" else 365.0)
