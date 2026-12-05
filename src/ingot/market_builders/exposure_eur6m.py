"""Configured Exposure Euribor 6M projection from raw ORE market sources."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path

import QuantLib as ql

from ingot.adapters.ore_market_selection import ResolvedMarketRole
from ingot.market.eur_swap_curves import EurSwapMarketSources, build_eur_swap_curve_closure


class ExposureEur6MSourceError(ValueError):
    """The requested Exposure projection does not match the pinned source."""


@dataclass(frozen=True)
class ExposureEur6MClosure:
    asof: date
    eur6m: ql.YieldTermStructure
    quote_ids: tuple[str, ...]
    max_quote_residual: float
    source_sha256: tuple[tuple[str, str], ...]


def build_exposure_eur6m_closure(curveconfig: Path, conventions: Path, market: Path,
                                 market_config: Path, asof: date,
                                 pricing_role: ResolvedMarketRole) -> ExposureEur6MClosure:
    """Build the selected EUR6M role from the same raw pricing configuration."""
    files = tuple(Path(path) for path in (curveconfig, conventions, market, market_config))
    closure = build_eur_swap_curve_closure(
        EurSwapMarketSources(*files), asof, pricing_role,
        required_indices=("EUR-EURIBOR-6M",))
    actual_hashes = tuple((name, sha256(path.read_bytes()).hexdigest())
                          for name, path in zip(
                              ("curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile"),
                              files))
    if actual_hashes != closure.source_hashes:
        raise ExposureEur6MSourceError("Exposure EUR6M source hashes differ from the curve bootstrap")
    projection = closure.euribor_6m
    if projection.day_counter != "A365F":
        raise ExposureEur6MSourceError("selected EUR6M projection day counter differs")
    residual = max(abs(value) for _, value in projection.residuals)
    if residual > 1e-10:
        raise ExposureEur6MSourceError(f"EUR6M helper reprice residual {residual}")
    curve = ql.DiscountCurve([ql.Date.from_date(day) for day, _ in projection.knots],
                             [df for _, df in projection.knots], ql.Actual365Fixed())
    curve.enableExtrapolation()
    return ExposureEur6MClosure(asof, curve, projection.quote_ids, residual, actual_hashes)


__all__ = ["ExposureEur6MClosure", "ExposureEur6MSourceError", "build_exposure_eur6m_closure"]
