"""Scoping and carry curves for one fixed-volatility equity extension."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .cross_asset_lgm import CrossAssetLgmSpec, _DiscountCurve


@dataclass(frozen=True, slots=True)
class EquityLgmFactor:
    """One Black-Scholes equity, in its own currency, on a full ordered LGM stream."""

    name: str
    currency: str
    spot: float
    sigma: float
    forecast_curve: _DiscountCurve
    dividend_curve: _DiscountCurve
    correlation: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if (not self.name or self.name.strip() != self.name
                or not all(isinstance(value, (float, int)) and not isinstance(value, bool)
                           and isfinite(value) and value > 0 for value in (self.spot, self.sigma))):
            raise ValueError("equity LGM requires explicit identity and positive spot and sigma")
        corr = np.asarray(self.correlation, dtype=np.float64)
        if (corr.ndim != 2 or not corr.shape[0] or corr.shape[0] != corr.shape[1]
                or not np.isfinite(corr).all()
                or not np.allclose(corr.T, corr, atol=1e-13, rtol=0)
                or not np.allclose(np.diag(corr), 1.0, atol=1e-13, rtol=0)
                or np.linalg.eigvalsh(corr)[0] < -1e-12):
            raise ValueError("equity LGM requires an explicit valid full correlation matrix")
        object.__setattr__(self, "correlation", tuple(map(tuple, corr)))

    def require_model(self, spec: CrossAssetLgmSpec, end: float) -> None:
        dim = len(spec.factor_order)
        corr = np.asarray(self.correlation)
        if (self.currency not in spec.currencies or not spec.rate_curves
                or corr.shape != (dim + 1, dim + 1)
                or not np.array_equal(corr[:-1, :-1], spec.correlation)):
            raise ValueError("equity needs a shared LGM model, correlation prefix and currency")
        reference = dict(spec.rate_curves)[self.currency].reference_date
        for curve in (self.forecast_curve, self.dividend_curve):
            if (curve.reference_date != reference or curve.day_counter != spec.process_clock
                    or curve.horizon < end):
                raise ValueError("equity carry curves must share the LGM process clock and cover the grid")

    @property
    def factor_key(self) -> str:
        return f"EQ:{self.name}"
