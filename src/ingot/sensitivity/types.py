"""Typed contracts shared by risk resolution and repricing kernels."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.fx_spot import FxSpotNodeBinding


class UnsupportedSensitivityError(ValueError):
    """A requested shift has no proved repricing path in this slice."""


@dataclass(frozen=True, slots=True)
class ResolvedShift:
    key: RiskFactorKey
    label: OREFactorLabel
    source_key: QuoteKey | BuiltNodeKey
    source_role: str
    representation: str
    unit: str
    currency: str | None
    domain: str
    size: float
    kind: str
    scheme: str
    fx_spot_binding: FxSpotNodeBinding | None = None
    # ORE target shift in semantic factor units. None uses the applied move.
    target_size: float | None = None

    def __post_init__(self) -> None:
        if self.target_size is not None and (
                isinstance(self.target_size, bool)
                or not isinstance(self.target_size, (int, float))
                or not isfinite(self.target_size) or self.target_size <= 0):
            raise ValueError("target shift size must be positive and finite")
        if self.key.kind == "FX_SPOT":
            if (self.fx_spot_binding is None
                    or self.fx_spot_binding.node_pair != tuple(self.key.qualifier.split("/"))
                    or self.fx_spot_binding.source_key != self.source_key):
                raise ValueError("FX sensitivity shift requires a matching explicit node/source binding")
        elif self.fx_spot_binding is not None:
            raise ValueError("FX node/source binding is only valid for an FX sensitivity shift")
