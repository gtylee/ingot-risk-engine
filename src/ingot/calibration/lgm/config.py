"""Resolved LGM calibration settings shared by source adapters and kernels."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ingot.scenario_identity import canonical_day_counter


@dataclass(frozen=True, slots=True)
class LgmCalibrationConfiguration:
    currency: str
    model_day_counter: str
    kappa: float
    float_spread_mapping: str
    configured_alpha_times: tuple[float, ...]
    initial_alpha_values: tuple[float, ...]
    calibration_expiries: tuple[str, ...]
    calibration_terms: tuple[str, ...]
    calibration_strikes: tuple[str, ...]
    source_simulation_sha256: str
    source_qualifier: str
    cloned_from: str | None = None

    def __post_init__(self) -> None:
        clock = canonical_day_counter(self.model_day_counter)
        if (len(self.currency) != 3 or not self.currency.isalpha()
                or clock not in {"ACT/360", "ACT/365F"}
                or not isfinite(self.kappa) or self.kappa < 0
                or not self.float_spread_mapping
                or any(not isfinite(x) or x <= 0 for x in self.configured_alpha_times)
                or any(b <= a for a, b in zip(self.configured_alpha_times,
                                               self.configured_alpha_times[1:]))
                or any(not isfinite(x) or x < 0 for x in self.initial_alpha_values)
                or len(self.initial_alpha_values) != len(self.configured_alpha_times) + 1
                or not self.calibration_expiries
                or len(self.calibration_expiries) != len(self.calibration_terms)
                or len(self.source_simulation_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_simulation_sha256)
                or not self.source_qualifier):
            raise ValueError("invalid resolved LGM calibration configuration")
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "model_day_counter", clock)
        object.__setattr__(self, "float_spread_mapping", self.float_spread_mapping.strip())


__all__ = ["LgmCalibrationConfiguration"]
