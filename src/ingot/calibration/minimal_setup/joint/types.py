"""Immutable source-bound calibration results and provenance checks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite

from ingot.curve_views import ContinuousCurveView
from ingot.simulation.lgm import LGMParams

_SOURCE_SIMULATION_SHA256 = "da10df8fa5f86244f66a327039f04db61d67e9bea7a9281869a9e48cff13e03c"
_CURRENCIES = ("EUR", "GBP")
_RHO_EUR_GBP = 0.3

def _valid_namespaced_source_hashes(
    source_hashes: tuple[tuple[str, str], ...], *, allow_empty: bool = False
) -> bool:
    names = tuple(name for name, _ in source_hashes)
    return ((allow_empty or bool(names))
            and len(names) == len(set(names))
            and all("/" in name and name.split("/", 1)[0] and name.split("/", 1)[1]
                    and len(digest) == 64
                    and all(char in "0123456789abcdef" for char in digest)
                    for name, digest in source_hashes))


def _merge_namespaced_source_hashes(
    sources: tuple[tuple[str, tuple[tuple[str, str], ...]], ...],
) -> tuple[tuple[str, str], ...]:
    """Merge source lists without losing the input-root identity of each file."""
    merged: dict[str, str] = {}
    for namespace, hashes in sources:
        names = tuple(name for name, _ in hashes)
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate source identities under {namespace}")
        for name, digest in hashes:
            if (not namespace or "/" in namespace or not name or "/" in name
                    or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("invalid namespaced source identity or SHA-256 digest")
            identity = f"{namespace}/{name}"
            previous = merged.get(identity)
            if previous is not None and previous != digest:
                raise ValueError(f"conflicting hashes for source identity {identity}")
            merged[identity] = digest
    result = tuple(sorted(merged.items()))
    if not _valid_namespaced_source_hashes(result):
        raise ValueError("source identities must be unique and namespaced")
    return result


@dataclass(frozen=True, slots=True)
class MinimalSetupSourceLgmFit:
    currency: str
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    market_prices: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    model_clock: str
    source_curve_digest: str
    projection_curve_digest: str
    source_simulation_sha256: str
    basket_fingerprint: str
    status: str = "converged"

    def __post_init__(self):
        if (self.currency not in _CURRENCIES or self.status != "converged"
                or self.model_clock != ("ACT/360" if self.currency == "EUR" else "ACT/365F")
                or len(self.alpha_values) != len(self.market_prices)
                or len(self.alpha_times) + 1 != len(self.alpha_values)
                or len(self.model_prices) != len(self.market_prices)
                or len(self.price_residuals) != len(self.market_prices)
                or not all(isfinite(x) and x >= 0 for x in self.alpha_values)
                or any(not isfinite(x) for x in (*self.alpha_times, *self.market_prices,
                                                  *self.model_prices, *self.price_residuals))
                or any(x <= 0 for x in self.alpha_times)
                or any(b <= a for a, b in zip(self.alpha_times, self.alpha_times[1:]))
                or any(x < 0 for x in self.market_prices)
                or not all((self.source_curve_digest, self.projection_curve_digest,
                            self.source_simulation_sha256, self.basket_fingerprint))
                or max((abs(x) for x in self.price_residuals), default=float("inf")) > 1e-8):
            raise ValueError("invalid or unsuccessful source LGM fit")

    @property
    def params(self) -> LGMParams:
        digest = sha256(repr((self.currency, self.alpha_times, self.alpha_values,
                              self.model_clock, self.source_curve_digest,
                              self.projection_curve_digest, self.source_simulation_sha256,
                              self.basket_fingerprint)).encode()).hexdigest()
        return LGMParams(self.alpha_times, self.alpha_values, (), (0.03,),
            model_reference_date=date(2016, 2, 5), model_day_counter=self.model_clock,
            provenance=f"ore-minimalsetup-lgm:v1;ccy={self.currency};fit={digest}")


@dataclass(frozen=True, slots=True)
class MinimalSetupSourceFxFit:
    sigma_times: tuple[float, ...]
    sigma_values: tuple[float, ...]
    expiries: tuple[date, ...]
    model_variances: tuple[float, ...]
    market_prices: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    target_forwards: tuple[float, ...]
    date_forwards: tuple[float, ...]
    model_forwards: tuple[float, ...]
    strikes: tuple[float, ...]
    option_types: tuple[str, ...]
    domestic_discounts: tuple[float, ...]
    eur_model_clock: str
    gbp_model_clock: str
    process_clock: str
    correlation: tuple[tuple[float, ...], ...]
    source_hashes: tuple[tuple[str, str], ...]
    status: str = "converged"
    scope: str = "pinned CrossCcyLGM bootstrap and AnalyticCcLgmFxOptionEngine variance; no native run"

    def __post_init__(self):
        if (self.status != "converged" or len(self.sigma_values) != len(self.expiries)
                or not self.expiries
                or len(self.sigma_times) + 1 != len(self.sigma_values)
                or any(len(values) != len(self.expiries) for values in (
                    self.model_variances, self.market_prices, self.model_prices,
                    self.price_residuals, self.target_forwards, self.date_forwards,
                    self.model_forwards, self.strikes, self.domestic_discounts))
                or any(not isfinite(x) or x < 0 for x in self.sigma_values)
                or any(not isfinite(x) for values in (self.sigma_times, self.model_variances,
                    self.market_prices, self.model_prices, self.price_residuals,
                    self.target_forwards, self.date_forwards, self.model_forwards,
                    self.strikes, self.domestic_discounts)
                       for x in values)
                or len(self.option_types) != len(self.expiries)
                or any(value not in {"Call", "Put"} for value in self.option_types)
                or any(value <= 0 for value in (*self.market_prices, *self.target_forwards,
                    *self.date_forwards, *self.model_forwards, *self.strikes,
                    *self.domestic_discounts))
                or any(value < 0 for value in self.model_variances)
                or any(value <= 0 for value in self.sigma_times)
                or any(b <= a for a, b in zip(self.sigma_times, self.sigma_times[1:]))
                or not _valid_namespaced_source_hashes(self.source_hashes, allow_empty=True)
                or max((abs(x) for x in self.price_residuals), default=float("inf")) > 1e-8):
            raise ValueError("invalid or unsuccessful source FX fit or source identities")


@dataclass(frozen=True, slots=True)
class MinimalSetupJointCalibration:
    eur_fit: MinimalSetupSourceLgmFit
    gbp_fit: MinimalSetupSourceLgmFit
    fx_fit: MinimalSetupSourceFxFit
    eur_params: LGMParams
    gbp_params: LGMParams
    eur_curve: ContinuousCurveView
    gbp_curve: ContinuousCurveView
    gbpeur_spot: float
    model_correlation: tuple[tuple[float, ...], ...]
    source_hashes: tuple[tuple[str, str], ...]
    fit_fingerprint: str
    calibration_source_clock: tuple[tuple[str, str], ...]
    process_clock: str = "Actual/Actual (ISDA)"
    measure: str = "LGM"

    def __post_init__(self):
        if (self.eur_fit.currency != "EUR" or self.gbp_fit.currency != "GBP"
                or self.eur_params != self.eur_fit.params or self.gbp_params != self.gbp_fit.params
                or self.gbpeur_spot <= 0 or not isfinite(self.gbpeur_spot)
                or self.fx_fit.process_clock != self.process_clock
                or self.fx_fit.eur_model_clock != "ACT/360"
                or self.fx_fit.gbp_model_clock != "ACT/365F"
                or self.process_clock != "Actual/Actual (ISDA)"
                or self.measure != "LGM"
                or not _valid_namespaced_source_hashes(self.source_hashes)
                or self.fx_fit.source_hashes != self.source_hashes
                or self.eur_curve.day_counter != "ACT/360"
                or self.gbp_curve.day_counter != "ACT/365F"
                or self.eur_curve.reference_date != self.gbp_curve.reference_date
                or self.eur_fit.source_simulation_sha256 != _SOURCE_SIMULATION_SHA256
                or self.gbp_fit.source_simulation_sha256 != _SOURCE_SIMULATION_SHA256
                or dict(self.source_hashes).get("engine/simulation.xml") != _SOURCE_SIMULATION_SHA256
                or dict(self.source_hashes).get("pythonore-pin/simulation.xml") != _SOURCE_SIMULATION_SHA256
                or dict(self.fx_fit.source_hashes).get("engine/simulation.xml") != _SOURCE_SIMULATION_SHA256
                or self.eur_fit.model_clock != "ACT/360"
                or self.gbp_fit.model_clock != "ACT/365F"
                or self.calibration_source_clock != (
                    ("EUR", "ACT/360"), ("GBP", "ACT/365F"),
                    ("FX", "EUR-domestic ACT/360"))
                or self.model_correlation != ((1.0, 0.3, 0.0),
                    (0.3, 1.0, 0.0), (0.0, 0.0, 1.0))
                or len(self.fit_fingerprint) != 64):
            raise ValueError("joint calibration currencies, clocks, curves, fit status, or source identities differ")
