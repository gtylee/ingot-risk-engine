"""Explicit ORE FX node to raw quote orientation bindings."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite

from ingot.risk_factors import QuoteKey


class FxSpotOrientation(Enum):
    """Whether the raw market quote follows or reverses the ORE node pair."""

    DIRECT = "direct"
    INVERSE = "inverse"


def _pair(value: tuple[str, str], label: str) -> tuple[str, str]:
    if (not isinstance(value, tuple) or len(value) != 2
            or any(not isinstance(ccy, str) or len(ccy) != 3
                   or not ccy.isascii() or not ccy.isalpha() for ccy in value)):
        raise ValueError(f"{label} must contain two three-letter currency codes")
    result = tuple(ccy.upper() for ccy in value)
    if result[0] == result[1]:
        raise ValueError(f"{label} must contain two distinct currencies")
    return result


def _positive_quote(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be positive and finite")
    result = float(value)
    if not isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return result


@dataclass(frozen=True, slots=True)
class FxSpotNodeBinding:
    """Map an oriented ORE spot node to one explicitly registered raw quote.

    ORE applies signed relative shifts to node value ``N`` as ``N * (1 + r)``
    and absolute shifts as ``N + a``. The repricing adapter converts each
    resulting node state back to source units with this direct or reciprocal
    mapping before rebuilding the raw market.
    """

    node_pair: tuple[str, str]
    source_pair: tuple[str, str]
    source_key: QuoteKey
    orientation: FxSpotOrientation

    def __post_init__(self) -> None:
        node_pair = _pair(self.node_pair, "ORE FX node pair")
        source_pair = _pair(self.source_pair, "raw FX source pair")
        if not isinstance(self.source_key, QuoteKey):
            raise ValueError("FX source mapping requires a QuoteKey")
        if self.source_key.value != f"FX/RATE/{source_pair[0]}/{source_pair[1]}":
            raise ValueError("FX source quote identifier differs from its oriented pair")
        if self.orientation is FxSpotOrientation.DIRECT:
            valid = source_pair == node_pair
        elif self.orientation is FxSpotOrientation.INVERSE:
            valid = source_pair == node_pair[::-1]
        else:
            valid = False
        if not valid:
            raise ValueError("FX source orientation differs from its ORE node pair")
        object.__setattr__(self, "node_pair", node_pair)
        object.__setattr__(self, "source_pair", source_pair)

    @classmethod
    def from_source_quote(cls, node_pair: tuple[str, str], source_key: QuoteKey) -> FxSpotNodeBinding:
        """Resolve direct versus inverse from an exact ``FX/RATE/CCY1/CCY2`` key."""
        node_pair = _pair(node_pair, "ORE FX node pair")
        if not isinstance(source_key, QuoteKey):
            raise ValueError("FX source mapping requires a QuoteKey")
        parts = source_key.value.split("/")
        if len(parts) != 4 or parts[:2] != ["FX", "RATE"]:
            raise ValueError("FX source mapping must name one explicit raw FX quote")
        source_pair = _pair((parts[2], parts[3]), "raw FX source pair")
        if source_pair == node_pair:
            orientation = FxSpotOrientation.DIRECT
        elif source_pair == node_pair[::-1]:
            orientation = FxSpotOrientation.INVERSE
        else:
            raise ValueError("FX source quote is neither direct nor inverse to its ORE node pair")
        return cls(node_pair, source_pair, source_key, orientation)

    def node_value_from_source(self, source_value: object) -> float:
        value = _positive_quote(source_value, "raw FX quote")
        node_value = value if self.orientation is FxSpotOrientation.DIRECT else 1.0 / value
        return _positive_quote(node_value, "ORE FX node value")

    def source_value_from_node(self, node_value: object) -> float:
        value = _positive_quote(node_value, "ORE FX node value")
        source_value = value if self.orientation is FxSpotOrientation.DIRECT else 1.0 / value
        return _positive_quote(source_value, "raw FX quote")
