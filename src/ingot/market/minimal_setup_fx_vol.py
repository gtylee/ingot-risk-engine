"""Source-bound FX volatility target value objects.

Raw XML selection lives in ``adapters.market_inputs.minimal_setup_fx_vol``;
Black target calculations live in ``products.fx_black``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import QuantLib as ql

from ingot.market_types import ResolvedMarketRole


@dataclass(frozen=True, slots=True)
class MinimalFxTarget:
    tenor: str
    expiry: date
    gbpeur_spot: float
    date_forward: float
    helper_forward: float
    strike_atmf: float
    quoted_vol: float
    eur_time: float
    target_eur_per_gbp: float
    independent_eur_per_gbp: float
    residual_eur_per_gbp: float


@dataclass(frozen=True, slots=True)
class MinimalFxVolClosure:
    asof: date
    source_pair: str
    calibration_pair: str
    source_quote_id: str
    source_quote_vol: float
    source_expiry: date
    source_quote_residual: float
    targets: tuple[MinimalFxTarget, ...]
    source_hashes: tuple[tuple[str, str], ...]
    volatility: ql.BlackConstantVol
    resolved_market_role: ResolvedMarketRole
    scope: str = "observed_ATM_Black_targets_no_CrossCcyLGM_fit"
