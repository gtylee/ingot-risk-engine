"""Model-independent contractual compression inputs."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from ingot.domain.analytics_request import Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.market.native_inputs import MarketConfiguration


@dataclass(frozen=True, slots=True)
class CompressionSource:
    """Valuation conventions and historical observations, without a model.

    Source curve identities (not curve node values) are bound at preparation.
    Known historical fixings are part of the resolved contractual economics.
    """

    portfolio: Portfolio = field(repr=False)
    context: ValuationContext
    market_configuration: MarketConfiguration
    fixings: Mapping[tuple[str, date], float] = field(repr=False)
    settings: ValuationSettings = ValuationSettings()

    def __post_init__(self):
        for obj,cls in ((self.portfolio,Portfolio),(self.context,ValuationContext),
                        (self.market_configuration,MarketConfiguration),(self.settings,ValuationSettings)):
            if not isinstance(obj,cls):
                raise TypeError("compression requires native typed portfolio, context, curve roles and settings")
        rows = {}
        for (name,day),value in self.fixings.items():
            if (not isinstance(name,str) or not name.strip() or type(day) is not date
                    or day > self.context.asof or isinstance(value,bool) or not isfinite(value)):
                raise ValueError("compression requires finite historical fixings on explicit named indices")
            key = name.strip().upper(),day
            if key in rows:
                raise ValueError("duplicate source fixing identity")
            rows[key] = float(value)
        object.__setattr__(self,"fixings",MappingProxyType(rows))
