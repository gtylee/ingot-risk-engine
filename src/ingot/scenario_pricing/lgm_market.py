"""Measure-preserving conditional curve views for ORE LGM scenarios."""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import contextmanager
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.market_builders.scenario_curve_grid import ScenarioCurveGrid
from ingot.scenario_pricing.curve_grid_validation import validate_conditional_curve_views
from ingot.scenario_pricing.curve_grid_validation import scenario_curve_fingerprint_key
from ingot.scenario_pricing.lgm_market_clock import LgmMarketClock
from ingot.scenario_pricing.lgm_conditional_bonds import RowBondCache, RowVectorCache
from ingot.scenario_pricing.lgm_moving_curve import MovingLgmCurveGrid
from ingot.scenario_pricing.lgm_yield_roles import (
    validate_additional_yield_roles, selected_yield_curve, local_cashflow_mark, local_to_reporting, raw_cashflow_mark,
)
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.lgm import LGM1F, DiscountCurve, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths


@dataclass(frozen=True, slots=True)
class LgmCurveBinding:
    """One selected source discount or forwarding curve."""

    currency: str
    reference: str
    curve: DiscountCurve

    def __post_init__(self) -> None:
        currency = self.currency.upper()
        if (len(currency) != 3 or not currency.isalpha()
                or not isinstance(self.reference, str) or not self.reference.strip()):
            raise ValueError("LGM curve binding requires explicit currency and source reference")
        object.__setattr__(self, "currency", currency)


@dataclass(frozen=True, slots=True)
class LgmScenarioMarket:
    """Selected conditional discount, projection, FX, and numeraire views.

    The process clock remains the path-grid clock. Each currency's model
    clock is retained separately from its parameterisation and exposed via
    :meth:`model_time`; native conditional bonds use the process coordinate
    supplied to ORE's scenario generator, just as its ``timeGrid_`` does.
    Valuation dates must be present on the exact scenario grid. Curve
    maturities may be exact off-grid dates supported by the selected source
    term structure. The scenario numeraire is the LGM numeraire for the first
    (domestic/measure) currency only.
    """

    paths: ScenarioPaths
    spec: CrossAssetLgmSpec
    discount_curves: Mapping[str, LgmCurveBinding]
    projection_curves: Mapping[str, LgmCurveBinding]
    conditional_discount_curves: Mapping[str, DiscountCurve] | None = None
    conditional_projection_curves: Mapping[str, DiscountCurve] | None = None
    conditional_curve_grid: ScenarioCurveGrid | None = None
    additional_yield_curves: Mapping[str, LgmCurveBinding] | None = None
    fixing_update_dates: tuple[date, ...] | None = None
    _clock: LgmMarketClock = field(init=False, repr=False, compare=False)
    _moving_curve: MovingLgmCurveGrid = field(init=False, repr=False, compare=False)
    _row_bonds: RowBondCache = field(init=False, repr=False, compare=False)
    _row_vectors: RowVectorCache = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        paths, spec = self.paths, self.spec
        discounts = {str(currency).upper(): curve
                     for currency, curve in self.discount_curves.items()}
        projections = {str(index): curve for index, curve in self.projection_curves.items()}
        conditional_discounts = dict(self.conditional_discount_curves or {})
        conditional_projections = dict(self.conditional_projection_curves or {})
        validate_conditional_curve_views(
            paths, discounts, projections, conditional_discounts,
            conditional_projections, self.conditional_curve_grid,
        )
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
            projection_fingerprint = paths.curve_fingerprints.get(
                scenario_curve_fingerprint_key("projection", binding.reference),
                paths.curve_fingerprints.get(binding.reference))
            if (not index or binding.currency not in currencies
                    or binding.curve.reference_date != paths.identity.clock_reference_date
                    or projection_fingerprint != curve_fingerprint(
                        binding.curve, paths.grid.calendar_dates, paths.grid.model_times)):
                raise ValueError(f"selected projection curve differs from the generated paths: {index}")
        if set(discounts) != set(currencies):
            raise ValueError("conditional market requires each selected scenario discount curve")
        for currency, binding in discounts.items():
            discount_fingerprint = paths.curve_fingerprints.get(
                scenario_curve_fingerprint_key("discount", binding.reference),
                paths.curve_fingerprints.get(binding.reference))
            if (binding.currency != currency
                    or binding.curve.reference_date != paths.identity.clock_reference_date
                    or discount_fingerprint != curve_fingerprint(
                        binding.curve, paths.grid.calendar_dates, paths.grid.model_times)):
                raise ValueError(f"selected scenario discount curve differs from generated paths: {currency}")
        additional = validate_additional_yield_roles(
            paths, spec, discounts, projections, self.additional_yield_curves,
            self.conditional_curve_grid, binding_type=LgmCurveBinding)
        fixing_dates = (tuple(self.fixing_update_dates) if self.fixing_update_dates is not None
                        else tuple(paths.grid.calendar_dates))
        path_dates = tuple(paths.grid.calendar_dates)
        if (not fixing_dates or fixing_dates[0] != path_dates[0]
                or any(a >= b for a, b in zip(fixing_dates, fixing_dates[1:]))
                or not set(fixing_dates) <= set(path_dates)):
            raise ValueError("fixing-update dates must be an ordered subset of the scenario path grid")
        object.__setattr__(self, "additional_yield_curves", MappingProxyType(additional))
        object.__setattr__(self, "fixing_update_dates", fixing_dates)
        object.__setattr__(self, "discount_curves", MappingProxyType(discounts))
        object.__setattr__(self, "projection_curves", MappingProxyType(projections))
        object.__setattr__(self, "conditional_discount_curves",
                           MappingProxyType(conditional_discounts))
        object.__setattr__(self, "conditional_projection_curves",
                           MappingProxyType(conditional_projections))
        object.__setattr__(self, "_clock", LgmMarketClock(paths, spec))
        object.__setattr__(self, "_row_bonds", RowBondCache())
        object.__setattr__(self, "_row_vectors", RowVectorCache())
        object.__setattr__(self, "_moving_curve", MovingLgmCurveGrid(
            paths, spec, self.discount_curves, self.projection_curves,
            self.conditional_discount_curves, self.conditional_projection_curves,
            self.conditional_curve_grid,
        ))

    @property
    def measure_currency(self) -> str:
        return self.spec.domestic_currency

    @property
    def process_clock(self) -> str:
        return self._clock.process_clock

    def process_time(self, value_date: date) -> float:
        """Return the exact native process coordinate for a grid date."""
        return self._clock.process_time(value_date)

    def model_time(self, currency: str, value_date: date) -> float:
        """Return the currency model's separate year-fraction coordinate."""
        return self._clock.model_time(currency, value_date)

    def process_time_at(self, value_date: date) -> float:
        """Resolve a date analytically on the source process clock."""
        return self._clock.process_time_at(value_date)

    def _coordinates(self, currency: str, valuation_date: date,
                     maturity_date: date) -> tuple[int, float, float]:
        return self._clock.coordinates(currency, valuation_date, maturity_date)

    @contextmanager
    def reuse_bonds_by_row(self):
        """Bounded exact-date bond reuse for one source-bound pricing session."""
        with self._row_bonds.session(), self._row_vectors.session():
            yield

    def conditional_bond(self, currency: str, valuation_date: date,
                         maturity_date: date, *, curve: DiscountCurve | None = None) -> np.ndarray:
        """Return ORE's state-conditional P(t,T) using the explicit market role."""
        return self._row_bonds.price(self, currency, valuation_date, maturity_date, curve=curve)

    def moving_curve_discount_nodes(self, currency: str, valuation_date: date,
                                    *, curve: DiscountCurve | None = None) -> np.ndarray:
        """Return ORE's scenario-date-tenor discount nodes for every path."""
        if self.conditional_curve_grid is None:
            raise ValueError("scenario-date curve nodes require a configured ScenarioSimMarket grid")
        code = currency.upper()
        row, time, _ = self._coordinates(code, valuation_date, valuation_date)
        return self._moving_curve.nodes(
            code, row, valuation_date, time, curve=curve)

    def forward_rate(self, index: str, valuation_date: date, value_date: date,
                     maturity_date: date, accrual: float) -> np.ndarray:
        """Project a simple named-index fixing from the moved ORE curve."""
        return self._row_vectors.vector(valuation_date, ("forward", index, value_date, maturity_date, accrual),
            lambda: self._forward_rate(index, valuation_date, value_date, maturity_date, accrual))

    def _forward_rate(self, index, valuation_date, value_date, maturity_date, accrual):
        binding = self.projection_curves.get(index)
        if binding is None:
            raise ValueError(f"no selected LGM projection curve for index {index}")
        if not isfinite(accrual) or accrual <= 0 or value_date < valuation_date:
            raise ValueError("future index period requires positive accrual and value date")
        curve = (self.conditional_projection_curves or {}).get(index, binding.curve)
        start = self.conditional_bond(binding.currency, valuation_date, value_date, curve=curve)
        end = self.conditional_bond(binding.currency, valuation_date, maturity_date, curve=curve)
        result = simple_forward_from_discounts(start, end, accrual)
        result = np.array(result, dtype=float, copy=True)
        if not np.isfinite(result).all():
            raise ValueError("conditional index forwards must be finite")
        result.setflags(write=False)
        return result

    def fx_spot(self, base_currency: str, quote_currency: str,
                value_date: date) -> np.ndarray:
        """Return quote units per base unit from the exact path date."""
        base, quote = base_currency.upper(), quote_currency.upper()
        return self._row_vectors.vector(value_date, ("spot", base, quote),
            lambda: self._fx_spot(base, quote, value_date))

    def _fx_spot(self, base, quote, value_date):
        if base == quote:
            raise ValueError("FX spot requires distinct currencies")
        try:
            row = self._clock.row(value_date)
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
            # Native models have a star of reporting-currency FX factors.
            # A foreign/foreign quote is the ratio of the two same-path
            # reporting quotes, never a separately sampled FX factor.
            measure = self.measure_currency
            if measure in {base, quote}:
                raise ValueError(f"no configured LGM FX factor for {base}/{quote}")
            result = self._fx_spot(base, measure, value_date) / self._fx_spot(quote, measure, value_date)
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

    def fx_index_forward(self, base_currency: str, quote_currency: str,
                         valuation_date: date, spot_value_date: date,
                         fixing_value_date: date) -> np.ndarray:
        """Forecast an ORE FX-index fixing using its spot settlement date.

        ORE's ``FxIndex::forecastFixing`` treats the scenario spot as a quote
        for ``spot_value_date`` and carries it to the fixing's value date.
        This is distinct from a spot-start FX forward when the index has a
        settlement lag.
        """
        if (spot_value_date < valuation_date
                or fixing_value_date < spot_value_date):
            raise ValueError("FX-index value dates must be ordered after valuation")
        base, quote = base_currency.upper(), quote_currency.upper()
        spot = self.fx_spot(base, quote, valuation_date)
        base_spot = self.conditional_bond(base, valuation_date, spot_value_date)
        base_fix = self.conditional_bond(base, valuation_date, fixing_value_date)
        quote_spot = self.conditional_bond(quote, valuation_date, spot_value_date)
        quote_fix = self.conditional_bond(quote, valuation_date, fixing_value_date)
        result = spot * (base_fix / base_spot) * (quote_spot / quote_fix)
        result = np.array(result, dtype=float, copy=True)
        if not np.isfinite(result).all() or np.any(result <= 0):
            raise ValueError("scenario FX-index fixings must be finite and positive")
        result.setflags(write=False)
        return result

    def yield_curve(self, currency: str, *, curve_id: str) -> LgmCurveBinding:
        """Resolve a physical source yield role on the existing local LGM factor."""
        return selected_yield_curve(self, currency, curve_id=curve_id)

    def conditional_yield_bond(self, currency: str, valuation_date: date,
                               maturity_date: date, *, curve_id: str) -> np.ndarray:
        """Local P(t,T) using an explicitly selected deterministic-basis yield role."""
        binding = self.yield_curve(currency, curve_id=curve_id)
        return self.conditional_bond(
            currency, valuation_date, maturity_date, curve=binding.curve)

    def local_cashflow_mark(self, currency: str, amount: np.ndarray | float,
                            valuation_date: date, payment_date: date, *,
                            curve_id: str | None = None) -> np.ndarray:
        """Ex-payment local PV, without FX conversion or numeraire deflation."""
        return local_cashflow_mark(
            self, currency, amount, valuation_date, payment_date, curve_id=curve_id)

    def local_to_reporting(self, currency: str, amount: np.ndarray | float,
                           valuation_date: date) -> np.ndarray:
        """Convert the completed local PV to raw reporting money once."""
        return local_to_reporting(self, currency, amount, valuation_date)

    def cashflow_mark(self, currency: str, amount: np.ndarray | float,
                      valuation_date: date, payment_date: date) -> np.ndarray:
        """Revalue a known local cashflow in raw measure-currency units."""
        return raw_cashflow_mark(self, currency, amount, valuation_date, payment_date)

    def deflate(self, raw_measure_currency_mark: np.ndarray,
                valuation_date: date) -> np.ndarray:
        """Divide a raw mark by the bound native LGM numeraire exactly once."""
        try:
            row = self._clock.row(valuation_date)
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


__all__ = ["LgmCurveBinding", "LgmScenarioMarket"]
