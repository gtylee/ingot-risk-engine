"""Measure-preserving conditional market views for ORE LGM scenarios.

ORE's cross-asset scenario generator moves each currency discount curve and
each named index forwarding curve to the current scenario state. Product
engines revalue against those curves, convert to the domestic currency, and
divide by the LGM numeraire once. This module provides that curve view without
turning LGM paths into domestic bank-account paths or adding a covariance
adjustment that the ordinary discounting engine does not apply.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.lgm import LGM1F, DiscountCurve, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths


@dataclass(frozen=True, slots=True)
class LgmProjectionCurve:
    """One selected source forwarding curve and its model currency."""

    currency: str
    reference: str
    curve: DiscountCurve

    def __post_init__(self) -> None:
        currency = self.currency.upper()
        if (len(currency) != 3 or not currency.isalpha()
                or not isinstance(self.reference, str) or not self.reference.strip()):
            raise ValueError("LGM projection curve requires explicit currency and source reference")
        object.__setattr__(self, "currency", currency)


@dataclass(frozen=True, slots=True)
class LgmScenarioMarket:
    """Selected conditional discount, projection, FX, and numeraire views.

    The process clock remains the path-grid clock. Each currency's model
    clock is retained separately from its parameterisation and exposed via
    :meth:`model_time`; native conditional bonds use the process coordinate
    supplied to ORE's scenario generator, just as its ``timeGrid_`` does.
    All valuation dates and curve maturities must be present on the exact
    scenario grid. The scenario numeraire is the LGM numeraire for the first
    (domestic/measure) currency only.
    """

    paths: ScenarioPaths
    spec: CrossAssetLgmSpec
    projection_curves: Mapping[str, LgmProjectionCurve]

    def __post_init__(self) -> None:
        paths, spec = self.paths, self.spec
        projections = {str(index): curve for index, curve in self.projection_curves.items()}
        currencies = spec.currencies
        if (paths.measure != "LGM" or paths.identity.measure != "LGM"
                or paths.base_currency != spec.domestic_currency
                or paths.measure_currency != spec.domestic_currency
                or paths.identity.base_currency != spec.domestic_currency
                or paths.identity.measure_currency != spec.domestic_currency
                or spec.measure != "LGM"
                or paths.grid.model_clock != spec.process_clock
                or tuple(paths.rate_states) != currencies
                or tuple(paths.model_fingerprints) != currencies
                or tuple(paths.numeraires) != currencies
                or tuple(paths.fx_spots) != tuple(factor.pair for factor in spec.fx_factors)):
            raise ValueError("conditional market requires the exact ordered LGM path/model identity")
        params = dict(spec.rate_params)
        curves = dict(spec.rate_curves)
        if set(curves) != set(currencies):
            raise ValueError("conditional market requires each selected LGM discount curve")
        for currency in currencies:
            curve, model_params = curves[currency], params[currency]
            if paths.model_fingerprints[currency] != parameter_fingerprint(model_params):
                raise ValueError(f"{currency} LGM parameters differ from the generated paths")
            if paths.curve_fingerprints.get(currency) != curve_fingerprint(
                    curve, paths.grid.calendar_dates, paths.grid.model_times):
                raise ValueError(f"{currency} discount curve differs from the generated paths")
            if (curve.reference_date != paths.identity.clock_reference_date
                    or not model_params.model_reference_date
                    or model_params.model_reference_date != curve.reference_date
                    or not model_params.model_day_counter
                    or curve.day_counter != model_params.model_day_counter):
                raise ValueError(f"{currency} model curve clock/reference binding is inconsistent")
            if currency == spec.domestic_currency:
                model = LGM1F(model_params)
                expected = np.vstack([
                    model.numeraire(t, paths.rate_states[currency][row], curve)
                    for row, t in enumerate(paths.grid.model_times)
                ])
                # ORE publishes this domestic LGM numeraire. Other currency
                # numeraire-like diagnostics are deliberately not substitutes.
                if not np.allclose(paths.numeraires[currency], expected,
                                   rtol=1e-12, atol=1e-12):
                    raise ValueError(f"{currency} LGM numeraire differs from its state and curve")
        expected_pairs = tuple(factor.pair for factor in spec.fx_factors)
        if set(paths.fx_spots) != set(expected_pairs):
            raise ValueError("conditional market FX factors differ from the generated path factors")
        for index, binding in projections.items():
            if (not index or binding.currency not in currencies
                    or binding.curve.reference_date != paths.identity.clock_reference_date
                    or paths.curve_fingerprints.get(binding.reference) != curve_fingerprint(
                        binding.curve, paths.grid.calendar_dates, paths.grid.model_times)):
                raise ValueError(f"selected projection curve differs from the generated paths: {index}")
        object.__setattr__(self, "projection_curves", MappingProxyType(projections))

    @property
    def measure_currency(self) -> str:
        return self.spec.domestic_currency

    @property
    def process_clock(self) -> str:
        return self.paths.grid.model_clock

    def process_time(self, value_date: date) -> float:
        """Return the exact native process coordinate for a grid date."""
        try:
            return self.paths.grid.model_times[self.paths.grid.calendar_dates.index(value_date)]
        except ValueError as exc:
            raise ValueError(f"valuation date is not on the exact LGM scenario grid: {value_date}") from exc

    def model_time(self, currency: str, value_date: date) -> float:
        """Return a separate parameter/model-clock year fraction for diagnostics."""
        code = currency.upper()
        try:
            params = dict(self.spec.rate_params)[code]
        except KeyError as exc:
            raise ValueError(f"no configured LGM model for {code}") from exc
        if value_date < params.model_reference_date:
            raise ValueError("model-clock date precedes the selected model reference date")
        from ingot.conventions.daycounts import year_fraction
        return year_fraction(params.model_day_counter, params.model_reference_date, value_date)

    def _coordinates(self, currency: str, valuation_date: date,
                     maturity_date: date) -> tuple[int, float, float]:
        code = currency.upper()
        if code not in self.spec.currencies:
            raise ValueError(f"no LGM rate factor for {code}")
        dates = self.paths.grid.calendar_dates
        try:
            row = dates.index(valuation_date)
            maturity_row = dates.index(maturity_date)
        except ValueError as exc:
            raise ValueError("conditional valuation and maturity dates must be on the exact scenario grid") from exc
        if maturity_date < valuation_date or maturity_row < row:
            raise ValueError("conditional maturity must not precede valuation date")
        return row, self.paths.grid.model_times[row], self.paths.grid.model_times[maturity_row]

    def conditional_bond(self, currency: str, valuation_date: date,
                         maturity_date: date, *, curve: DiscountCurve | None = None) -> np.ndarray:
        """Return ORE's state-conditional ``P(t,T)`` for every path.

        ``curve`` may be the selected index/yield curve; omitting it selects
        the currency's configured model discount curve. Curve and dates stay
        on the native process-time grid, while the chosen model parameter
        clock remains independently bound in ``LGMParams``.
        """
        code = currency.upper()
        row, t, maturity = self._coordinates(code, valuation_date, maturity_date)
        if maturity == t:
            result = np.ones(len(self.paths.path_ids), dtype=float)
        else:
            selected = dict(self.spec.rate_curves)[code] if curve is None else curve
            state = self.paths.rate_states[code][row]
            result = np.asarray(LGM1F(dict(self.spec.rate_params)[code]).conditional_bond(
                t, maturity, state, selected), dtype=float)
        result = np.array(result, dtype=float, copy=True)
        if result.shape != (len(self.paths.path_ids),) or not np.isfinite(result).all() or np.any(result <= 0):
            raise ValueError("conditional bond must be a finite positive path vector")
        result.setflags(write=False)
        return result

    def forward_rate(self, index: str, valuation_date: date, value_date: date,
                     maturity_date: date, accrual: float) -> np.ndarray:
        """Project a simple named-index fixing from the moved ORE curve."""
        binding = self.projection_curves.get(index)
        if binding is None:
            raise ValueError(f"no selected LGM projection curve for index {index}")
        if not isfinite(accrual) or accrual <= 0 or value_date < valuation_date:
            raise ValueError("future index period requires positive accrual and value date")
        start = self.conditional_bond(binding.currency, valuation_date, value_date,
                                      curve=binding.curve)
        end = self.conditional_bond(binding.currency, valuation_date, maturity_date,
                                    curve=binding.curve)
        result = (start / end - 1.0) / accrual
        result = np.array(result, dtype=float, copy=True)
        if not np.isfinite(result).all():
            raise ValueError("conditional index forwards must be finite")
        result.setflags(write=False)
        return result

    def fx_spot(self, base_currency: str, quote_currency: str,
                value_date: date) -> np.ndarray:
        """Return quote units per base unit from the exact path date."""
        base, quote = base_currency.upper(), quote_currency.upper()
        if base == quote:
            raise ValueError("FX spot requires distinct currencies")
        try:
            row = self.paths.grid.calendar_dates.index(value_date)
        except ValueError as exc:
            raise ValueError("FX spot date must be on the exact scenario grid") from exc
        for factor in self.spec.fx_factors:
            if (factor.base_currency, factor.quote_currency) == (base, quote):
                result = self.paths.fx_spots[factor.pair][row]
                break
            if (factor.base_currency, factor.quote_currency) == (quote, base):
                result = 1.0 / self.paths.fx_spots[factor.pair][row]
                break
        else:
            raise ValueError(f"no configured LGM FX factor for {base}/{quote}")
        result = np.array(result, dtype=float, copy=True)
        if result.shape != (len(self.paths.path_ids),) or not np.isfinite(result).all() or np.any(result <= 0):
            raise ValueError("scenario FX spot must be a finite positive path vector")
        result.setflags(write=False)
        return result

    def fx_forward(self, base_currency: str, quote_currency: str,
                   valuation_date: date, maturity_date: date) -> np.ndarray:
        """Forecast quote-per-base FX from moved discount curves.

        This is the ordinary market FX-forward relation ``S * P_base/P_quote``
        used by the discounting engine. It adds no future FX/rate covariance
        correction.
        """
        base, quote = base_currency.upper(), quote_currency.upper()
        spot = self.fx_spot(base, quote, valuation_date)
        base_bond = self.conditional_bond(base, valuation_date, maturity_date)
        quote_bond = self.conditional_bond(quote, valuation_date, maturity_date)
        result = spot * base_bond / quote_bond
        result = np.array(result, dtype=float, copy=True)
        if not np.isfinite(result).all() or np.any(result <= 0):
            raise ValueError("scenario FX forwards must be finite and positive")
        result.setflags(write=False)
        return result

    def cashflow_mark(self, currency: str, amount: np.ndarray | float,
                      valuation_date: date, payment_date: date) -> np.ndarray:
        """Revalue a known local cashflow in raw measure-currency units."""
        code = currency.upper()
        if code not in self.spec.currencies:
            raise ValueError(f"no configured LGM rate factor for {code}")
        if valuation_date not in self.paths.grid.calendar_dates:
            raise ValueError("valuation date is not on the exact LGM scenario grid")
        local = np.asarray(amount, dtype=float)
        if local.ndim == 0:
            local = np.full(len(self.paths.path_ids), float(local))
        if local.shape != (len(self.paths.path_ids),) or not np.isfinite(local).all():
            raise ValueError("known cashflow amount must be a finite path vector")
        if payment_date <= valuation_date:
            result = np.zeros(len(self.paths.path_ids), dtype=float)
            result.setflags(write=False)
            return result
        discount = self.conditional_bond(code, valuation_date, payment_date)
        conversion = (np.ones(len(self.paths.path_ids)) if code == self.measure_currency else
                      self.fx_spot(code, self.measure_currency, valuation_date))
        result = local * discount * conversion
        if not np.isfinite(result).all():
            raise ValueError("raw conditional cashflow marks must be finite")
        result.setflags(write=False)
        return result

    def deflate(self, raw_measure_currency_mark: np.ndarray,
                valuation_date: date) -> np.ndarray:
        """Divide a raw mark by the bound native LGM numeraire exactly once."""
        try:
            row = self.paths.grid.calendar_dates.index(valuation_date)
        except ValueError as exc:
            raise ValueError("numeraire date must be on the exact scenario grid") from exc
        mark = np.asarray(raw_measure_currency_mark, dtype=float)
        numeraire = self.paths.numeraires[self.measure_currency][row]
        if (mark.shape != (len(self.paths.path_ids),) or not np.isfinite(mark).all()
                or not np.isfinite(numeraire).all() or np.any(numeraire <= 0)):
            raise ValueError("deflation requires a finite raw mark and positive LGM numeraire")
        result = np.array(mark / numeraire, dtype=float, copy=True)
        result.setflags(write=False)
        return result


__all__ = ["LgmProjectionCurve", "LgmScenarioMarket"]
