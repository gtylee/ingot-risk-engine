"""Resolve quoted FX ATM/RR/BF data to strike/volatility smile nodes.

The resolver covers the ordinary Black delta conventions used by ORE FX
volatility quotes. Premium-adjusted delta quotes require an explicitly
separate policy and are rejected here.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt

import QuantLib as ql

from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class FxDeltaSmile:
    """One expiry's ATM, risk reversal and butterfly quotes in decimal units."""

    spot: float
    domestic_discount: float
    foreign_discount: float
    expiry_time: float
    atm_volatility: float
    risk_reversal: float
    butterfly: float
    delta: float = 0.25
    delta_type: str = "Forward"
    atm_delta_type: str | None = None
    atm_type: str = "AtmForward"
    displacement: float = 0.0

    def __post_init__(self) -> None:
        for name in ("spot", "domestic_discount", "foreign_discount", "expiry_time",
                     "atm_volatility", "risk_reversal", "butterfly", "delta",
                     "displacement"):
            value = getattr(self, name)
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if (self.spot <= 0 or self.domestic_discount <= 0 or self.foreign_discount <= 0
                or self.expiry_time <= 0 or self.atm_volatility <= 0
                or not 0 < self.delta < 0.5 or self.displacement < 0):
            raise ValueError("invalid FX smile market inputs")
        allowed_deltas = {"Spot", "Forward", "PaSpot", "PaForward"}
        if self.delta_type not in allowed_deltas:
            raise UnsupportedInputError(f"unsupported FX delta convention {self.delta_type!r}")
        if self.atm_delta_type is not None and self.atm_delta_type not in allowed_deltas:
            raise UnsupportedInputError(f"unsupported FX ATM delta convention {self.atm_delta_type!r}")
        if self.atm_type not in {"AtmForward", "AtmSpot", "AtmDeltaNeutral"}:
            raise UnsupportedInputError(f"unsupported FX ATM convention {self.atm_type!r}")
        put_vol = self.atm_volatility + self.butterfly - self.risk_reversal / 2
        call_vol = self.atm_volatility + self.butterfly + self.risk_reversal / 2
        if put_vol <= 0 or call_vol <= 0:
            raise ValueError("RR/BF quotes imply non-positive wing volatility")

    @property
    def forward(self) -> float:
        return self.spot * self.foreign_discount / self.domestic_discount

    @property
    def wing_volatilities(self) -> tuple[float, float]:
        """Return put then call vol using market RR=call-put, BF=mean-ATM."""
        return (self.atm_volatility + self.butterfly - self.risk_reversal / 2,
                self.atm_volatility + self.butterfly + self.risk_reversal / 2)

    def strike_nodes(self) -> tuple[tuple[float, float], ...]:
        """Return sorted (strike, vol) nodes for put wing, ATM, call wing."""
        delta_types = {"Spot": ql.DeltaVolQuote.Spot, "Forward": ql.DeltaVolQuote.Fwd,
                       "PaSpot": ql.DeltaVolQuote.PaSpot, "PaForward": ql.DeltaVolQuote.PaFwd}
        delta_type = delta_types[self.delta_type]
        atm_types = {
            "AtmForward": ql.DeltaVolQuote.AtmFwd,
            "AtmSpot": ql.DeltaVolQuote.AtmSpot,
            "AtmDeltaNeutral": ql.DeltaVolQuote.AtmDeltaNeutral,
        }
        atm_calc = ql.BlackDeltaCalculator(
            ql.Option.Call, delta_type, self.spot, self.domestic_discount,
            self.foreign_discount, self.atm_volatility * sqrt(self.expiry_time))
        atm_delta_types = {"Spot": ql.DeltaVolQuote.Spot, "Forward": ql.DeltaVolQuote.Fwd,
                           "PaSpot": ql.DeltaVolQuote.PaSpot, "PaForward": ql.DeltaVolQuote.PaFwd}
        if self.atm_delta_type is not None:
            atm_calc = ql.BlackDeltaCalculator(
                ql.Option.Call, atm_delta_types[self.atm_delta_type], self.spot,
                self.domestic_discount, self.foreign_discount,
                self.atm_volatility * sqrt(self.expiry_time))
        atm_strike = float(atm_calc.atmStrike(atm_types[self.atm_type]))
        put_vol, call_vol = self.wing_volatilities
        put_calc = ql.BlackDeltaCalculator(
            ql.Option.Put, delta_type, self.spot, self.domestic_discount,
            self.foreign_discount, put_vol * sqrt(self.expiry_time))
        call_calc = ql.BlackDeltaCalculator(
            ql.Option.Call, delta_type, self.spot, self.domestic_discount,
            self.foreign_discount, call_vol * sqrt(self.expiry_time))
        put_strike = float(put_calc.strikeFromDelta(-self.delta))
        call_strike = float(call_calc.strikeFromDelta(self.delta))
        nodes = ((put_strike, put_vol), (atm_strike, self.atm_volatility),
                 (call_strike, call_vol))
        if (any(not isfinite(k) or k + self.displacement <= 0 for k, _ in nodes)
                or not put_strike < atm_strike < call_strike):
            raise UnsupportedInputError("FX delta smile strikes are invalid or not ordered around ATM")
        return nodes


__all__ = ["FxDeltaSmile"]
