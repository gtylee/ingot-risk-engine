"""Pinned Exposure Euribor 6M projection from the shared original ORE inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path

import QuantLib as ql

from ingot.market.example51 import build_example51_eur_closure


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
                                 market_config: Path, asof: date) -> ExposureEur6MClosure:
    """Reuse the verified shared EUR1D/EUR6M bootstrap and dated source knots.

    Exposure and Example51 point at the same four raw files. The independent
    Exposure EUR1D builder is checked against the shared source in assembly.
    """
    if asof != date(2016, 2, 5):
        raise ExposureEur6MSourceError("only pinned 2016-02-05 Exposure snapshot is supported")
    files = (Path(curveconfig), Path(conventions), Path(market), Path(market_config))
    shared = files[0].parent
    expected = tuple(shared / name for name in
                     ("curveconfig.xml", "conventions.xml", "market_20160205.txt", "todaysmarket.xml"))
    if tuple(path.resolve() for path in files) != tuple(path.resolve() for path in expected):
        raise ExposureEur6MSourceError("Exposure EUR6M source paths differ from shared ORE input set")
    closure = build_example51_eur_closure(shared)
    actual_hashes = tuple((name, sha256(path.read_bytes()).hexdigest())
                          for (name, _), path in zip(closure.source_hashes, files))
    if actual_hashes != closure.source_hashes:
        raise ExposureEur6MSourceError("Exposure EUR6M source hashes differ from bootstrap")
    projection = closure.euribor_6m
    if projection.curve_id != "EUR6M" or projection.day_counter != "A365F":
        raise ExposureEur6MSourceError("shared EUR6M projection convention changed")
    residual = max(abs(value) for _, value in projection.residuals)
    if residual > 1e-10:
        raise ExposureEur6MSourceError(f"EUR6M helper reprice residual {residual}")
    curve = ql.DiscountCurve([ql.Date.from_date(day) for day, _ in projection.knots],
                             [df for _, df in projection.knots], ql.Actual365Fixed())
    curve.enableExtrapolation()
    return ExposureEur6MClosure(asof, curve, projection.quote_ids, residual, actual_hashes)


__all__ = ["ExposureEur6MClosure", "ExposureEur6MSourceError", "build_exposure_eur6m_closure"]
