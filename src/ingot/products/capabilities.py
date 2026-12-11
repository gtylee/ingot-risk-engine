"""Small declarative product operation contracts for staged API routing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from ingot.errors import UnsupportedAnalyticsError


@dataclass(frozen=True, slots=True)
class ProductCapability:
    product: str
    handlers: Mapping[str, Callable]
    unsupported: Mapping[str, str]
    market_roles: tuple[str, ...]
    lifecycle_events: tuple[str, ...]

    def __post_init__(self) -> None:
        handlers = dict(self.handlers)
        unsupported = dict(self.unsupported)
        ops = {"price", "value_on_states", "paid_cashflows", "state_delta"}
        if (not self.product or set(handlers) & set(unsupported)
                or set(handlers) | set(unsupported) != ops
                or any(not callable(fn) for fn in handlers.values())):
            raise ValueError("capability must explicitly resolve all four product operations")
        object.__setattr__(self, "handlers", handlers)
        object.__setattr__(self, "unsupported", unsupported)
        object.__setattr__(self, "market_roles", tuple(self.market_roles))
        object.__setattr__(self, "lifecycle_events", tuple(self.lifecycle_events))

    def invoke(self, operation: str, *args, **kwargs):
        if operation in self.unsupported:
            raise UnsupportedAnalyticsError(
                f"{self.product} {operation} unsupported: {self.unsupported[operation]}")
        try:
            handler = self.handlers[operation]
        except KeyError as exc:
            raise UnsupportedAnalyticsError(
                f"{self.product} operation {operation!r} is not declared") from exc
        return handler(*args, **kwargs)
