"""Generate ORE-ordered scenario paths from explicit Exposure market inputs."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from datetime import date
from hashlib import sha256
from math import isfinite, log
from typing import Iterator

import QuantLib as ql
import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.adapters.scenario_inputs.ore_exposure_curve_identity import (
    exposure_curve_fingerprints,
)
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions._grid import _day_counter
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.cross_asset_equity import EquityLgmFactor
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.cross_asset_paths import simulate_cross_asset_paths, iter_cross_asset_path_slabs
from ingot.simulation.lgm import LGM1F, lgm_numeraire_value, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint

from .ore_exposure_model import OreExposureModelSource
from .ore_exposure_generated_paths import OreExposureGeneratedPaths
from .ore_exposure_scenario_market import OreExposureScenarioMarket


class _GridCurveView:
    """Source curve view on the ORE process event grid.

    CrossAssetStateProcess queries this view only at configured event dates,
    which are retained exactly for the scenario identity. ORE passes the
    numeric process time directly into the selected term structure: its
    day counter need not be the DateGrid clock. Using a dated lookup here
    would silently change the FX carry and LGM numeraire. Dated lookups for
    contractual pricing remain available separately through discount_at_date.
    """

    def __init__(self, reference: str, curve, source: OreExposureModelSource,
                 provenance: str, *, model_day_counter: str | None = None):
        self.reference_date = source.asof
        self.process_clock = source.grid.model_clock
        self.day_counter = model_day_counter or self.process_clock
        self.horizon = float(source.grid.model_times[-1])
        self.provenance = provenance
        self.interpolation = f"{type(curve).__name__}:{curve.dayCounter().name()}"
        self._reference = reference
        self._curve = curve
        self._grid = source.grid
        self._times = tuple(source.grid.model_times)
        self._dates = tuple(source.grid.calendar_dates)
        self._day_counter = _day_counter(self.process_clock)
        self._event_times = {}
        self._exact_rows = None
        if curve.referenceDate() != _qdate(source.asof):
            raise UnsupportedInputError(f"market curve {reference} reference date differs from ORE asof")
        try:
            source_max_date = curve.maxDate()
            source_extrapolation = bool(curve.allowsExtrapolation())
        except (AttributeError, RuntimeError) as exc:
            raise UnsupportedInputError(
                f"market curve {reference} lacks explicit source extrapolation metadata") from exc
        grid_end = _qdate(self._dates[-1])
        source_max_time = curve.dayCounter().yearFraction(
            curve.referenceDate(), source_max_date)
        exceeds_source_horizon = (source_max_date < grid_end
                                  or self._times[-1] > source_max_time)
        if exceeds_source_horizon and not source_extrapolation:
            raise UnsupportedInputError(f"market curve {reference} does not cover the ORE simulation grid")
        self._source_allows_extrapolation = source_extrapolation
        source_policy = "enabled" if source_extrapolation else "disabled"
        horizon_policy = (
            ";event-grid-uses-source-extrapolation"
            if exceeds_source_horizon else ";event-grid-within-source-horizon"
        )
        self.extrapolation_policy = (
            f"event-grid-bounded;source-extrapolation-{source_policy}{horizon_policy};"
            "source-max-date="
            f"{date(source_max_date.year(), source_max_date.month(), source_max_date.dayOfMonth()).isoformat()}"
        )
        discounts = tuple(self._source_time_discount(time) for time in self._times)
        if not all(isfinite(value) and value > 0 for value in discounts):
            raise UnsupportedInputError(f"market curve {reference} has invalid grid discounts")
        self._discounts = discounts

    def _source_discount(self, value_date: date) -> float:
        return float(self._curve.discount(_qdate(value_date), self._source_allows_extrapolation))

    def _source_time_discount(self, time: float) -> float:
        return float(self._curve.discount(float(time), self._source_allows_extrapolation))

    def time_from_date(self, value_date: date) -> float:
        # This view owns one date-only process clock. Fingerprint every
        # slab against live values, without re-entering QuantLib for each
        # previously resolved date. Bound storage by the number of grid dates.
        key = self.reference_date, value_date
        if key not in self._event_times:
            t = float(self._day_counter.yearFraction(_qdate(self.reference_date), _qdate(value_date)))
            if len(self._event_times) < len(self._dates):
                self._event_times[key] = t
            return t
        return self._event_times[key]

    def _index(self, time: float) -> int:
        value = float(time)
        # SimulationGrid guarantees increasing times. Preserve the first
        # matching event even if several fall within the original tolerance.
        if self._exact_rows is None:
            # A close predecessor must win even for an exact later time.
            self._exact_rows = {t: i for i, t in enumerate(self._times)
                                if (not i or t - self._times[i - 1] > 1e-12) and isfinite(t)}
        exact = self._exact_rows.get(value)
        if exact is not None:
            return exact
        index = bisect_left(self._times, value)
        while index and abs(value - self._times[index - 1]) <= 1e-12:
            index -= 1
        if index < len(self._times) and abs(value - self._times[index]) <= 1e-12:
            return index
        raise ValueError(f"curve {self._reference} is bound only to configured ORE event dates")

    def discount(self, time: float) -> float:
        return self._discounts[self._index(time)]

    def discount_at_date(self, value_date: date) -> float:
        if value_date < self.reference_date:
            raise ValueError(f"curve {self._reference} cannot discount before its reference date")
        qdate = _qdate(value_date)
        if qdate > self._curve.maxDate() and not self._source_allows_extrapolation:
            raise ValueError(f"curve {self._reference} does not allow source extrapolation to {value_date}")
        return self._source_discount(value_date)

    @property
    def source_reference(self) -> str:
        """Exact physical source curve reference, independent of its role clock."""
        return self._reference

    @property
    def term_structure(self):
        """Expose the selected QuantLib curve for sampling-recipe validation."""
        return self._curve

    def instantaneous_forward(self, time: float) -> float:
        index = self._index(time)
        if index == 0:
            left, right = 0, 1
        elif index == len(self._times) - 1:
            left, right = index - 1, index
        else:
            left, right = index - 1, index + 1
        return -(log(self._discounts[right]) - log(self._discounts[left])) / (
            self._times[right] - self._times[left])


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _curve_map(source: OreExposureModelSource, market: OreExposureScenarioMarket):
    expected_roles = {
        role: source.market_roles[role].selected_configuration
        for role in ("lgmcalibration", "fxcalibration", "simulation")
    }
    for role, configuration in expected_roles.items():
        if market.role_configurations.get(role) != configuration:
            raise UnsupportedInputError(
                f"scenario market {role} role differs from the resolved ORE source configuration")
    model_curves = (dict(market.discount_curves) | dict(market.calibration_discount_curves)
                    if source.model_discount_role == "lgmcalibration"
                    else market.discount_curves)
    required_model_refs = {reference for _currency, reference in source.model_discount_references}
    required_scenario_refs = {reference for _currency, reference in source.scenario_discount_references}
    required_forward_refs = {reference for _index, reference in source.forward_references}
    required_fx_refs = {item.source_reference for item in source.fx_spot_bindings}
    for reference in sorted(required_model_refs - set(model_curves)):
        raise UnsupportedInputError(
            f"scenario market is missing selected discount curve {reference}")
    for reference in sorted(required_scenario_refs - set(market.discount_curves)):
        raise UnsupportedInputError(f"scenario market is missing selected simulation discount curve {reference}")
    for reference in sorted(required_forward_refs - set(market.forward_curves)):
        raise UnsupportedInputError(f"scenario market is missing selected forwarding curve {reference}")
    for reference in sorted(required_fx_refs - set(market.fx_spots)):
        raise UnsupportedInputError(f"scenario market is missing selected FX spot {reference}")
    for reference in sorted(required_model_refs | required_scenario_refs | required_forward_refs | required_fx_refs):
        if reference not in market.object_provenance:
            raise UnsupportedInputError(f"scenario market lacks source provenance for {reference}")
    return required_scenario_refs, required_forward_refs, required_fx_refs


def _iter_ore_exposure_paths(
    source: OreExposureModelSource,
    market: OreExposureScenarioMarket,
    *,
    path_count: int | None = None,
    run_id: str | None = None,
    equity: EquityLgmFactor | None = None,
    path_batch_size: int | None = None,
) -> Iterator[OreExposureGeneratedPaths]:
    """Generate source-ordered LGM paths and domestic-measure bank accounts."""
    if market.asof != source.asof:
        raise UnsupportedInputError("scenario market asof differs from ORE Exposure input")
    count = source.model.process.samples if path_count is None else path_count
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0 or count > source.model.process.samples:
        raise ValueError("scenario path count must be a positive prefix of ORE Samples")
    discount_refs, forward_refs, fx_refs = _curve_map(source, market)
    model_curves = (dict(market.discount_curves) | dict(market.calibration_discount_curves)
                    if source.model_discount_role == "lgmcalibration"
                    else market.discount_curves)
    model_ref_by_currency = dict(source.model_discount_references)
    curve_views = {}
    rate_params = dict(source.rate_params)
    for currency, reference in model_ref_by_currency.items():
        curve_views[currency] = _GridCurveView(
            reference, model_curves[reference], source,
            market.object_provenance[reference],
            model_day_counter=rate_params[currency].model_day_counter)
    if set(curve_views) != set(source.model.cross_asset.currencies):
        raise UnsupportedInputError("LGM source discount curves do not cover every ordered currency")
    fx_spots = {}
    for binding in source.fx_spot_bindings:
        value = float(market.fx_spots[binding.source_reference])
        if not isfinite(value) or value <= 0:
            raise UnsupportedInputError(f"source FX spot {binding.source_reference} must be positive and finite")
        fx_spots[binding.model_pair] = 1.0 / value if binding.invert_source_quote else value

    cross = source.model.cross_asset
    spec = CrossAssetLgmSpec(
        cross.domestic_currency, cross.currencies, source.rate_params,
        tuple((currency, curve_views[currency]) for currency in cross.currencies),
        source.fx_factors, cross.correlation, cross.measure, source.grid.model_clock,
    )
    stream = source.stream
    if equity is not None:
        full_order = (*stream.factor_order, equity.factor_key)
        if stream.full_factor_order != full_order or source.closeout_grid is not None:
            raise UnsupportedInputError("fixed equity simulation differs from the source order or uses closeout")
        stream = replace(stream, factor_order=full_order)
    curve_ids = {}
    for currency, reference in model_ref_by_currency.items():
        curve_ids[currency] = curve_fingerprint(
            curve_views[currency], source.grid.calendar_dates, source.grid.model_times)
    def fingerprint_view(reference, curve):
        return _GridCurveView(reference, curve, source, market.object_provenance[reference])

    scenario_discount_refs = {reference for _currency, reference in source.scenario_discount_references}
    curve_ids.update(exposure_curve_fingerprints(
        scenario_discount_refs, forward_refs, market.discount_curves, market.forward_curves,
        fingerprint_view, source.grid.calendar_dates, source.grid.model_times))

    content = (
        source.source_sha256, tuple((key, market.source_sha256[key])
            for key in sorted(market.source_sha256)),
        cross.domestic_currency, cross.currencies, cross.factor_order,
        tuple((currency, parameter_fingerprint(value)) for currency, value in source.rate_params),
        tuple((factor.pair, factor.sigma_times, factor.sigma_values) for factor in source.fx_factors),
        cross.correlation, cross.measure, source.grid.model_clock,
        tuple((key, curve_ids[key]) for key in sorted(curve_ids)),
        tuple(sorted(fx_spots.items())), source.stream.algorithm, source.stream.seed,
        tuple(source.grid.calendar_dates), tuple(source.grid.model_times),
        tuple(stream.path_ids[:count]),
    )
    if source.stream.full_factor_order != source.stream.factor_order:
        content += (source.stream.full_factor_order,)
    if equity is not None:
        fingerprints = tuple(curve_fingerprint(curve, source.grid.calendar_dates, source.grid.model_times)
                             for curve in (equity.forecast_curve, equity.dividend_curve))
        content += (equity.factor_key, equity.currency, equity.spot, equity.sigma,
                    equity.correlation, fingerprints)
    model_spec_fingerprint = sha256(repr(content).encode("utf-8")).hexdigest()
    if run_id is not None and not run_id.strip():
        raise ValueError("scenario run_id must be nonempty")
    resolved_run_id = run_id if run_id is not None else f"ore-exposure:{model_spec_fingerprint[:24]}"
    initial = {currency: 0.0 for currency in cross.currencies}
    if path_batch_size is None:
        slabs = (simulate_cross_asset_paths(
            spec, source.grid, stream, count, initial_rate_states=initial,
            initial_fx_spots=fx_spots, equity=equity),)
    else:
        slabs = iter_cross_asset_path_slabs(
            spec, source.grid, stream, count, path_batch_size,
            initial_rate_states=initial, initial_fx_spots=fx_spots, equity=equity)
    # Event discounts and loadings belong to this request's fixed-process
    # snapshot. Preserve the original scalar clock and elementwise formula.
    coefficients = {}
    for currency in cross.currencies:
        model = LGM1F(rate_params[currency])
        curve = curve_views[currency]
        coefficients[currency] = np.asarray([
            (curve.discount(t), model.H(t), model.zeta(t)) for t in source.grid.model_times
        ], dtype=float).T[:, :, None]
    for factor_paths in slabs:
        rates = {currency: factor_paths.rate(currency) for currency in cross.currencies}
        fx = {factor.pair: np.exp(factor_paths.fx_log_spot(factor.pair))
              for factor in source.fx_factors}
        numeraires = {}
        for currency in cross.currencies:
            discount, h, zeta = coefficients[currency]
            values = lgm_numeraire_value(discount, h, zeta, rates[currency], exp_fn=np.exp)
            values /= values[0].copy()
            numeraires[currency] = values

        identity = ScenarioIdentity(
            resolved_run_id, cross.domestic_currency, cross.domestic_currency,
            cross.measure, source.asof, source.grid.model_clock, factor_paths.path_ids,
        )
        scenarios = ScenarioPaths(
            rates, fx, numeraires, source.grid, factor_paths.path_ids,
            cross.domestic_currency, cross.domestic_currency, cross.measure, identity,
            {currency: parameter_fingerprint(value) for currency, value in source.rate_params},
            model_spec_fingerprint, curve_ids, _grid_fingerprint(source.grid),
        )
        yield OreExposureGeneratedPaths(
            scenarios, factor_paths.factor_order, factor_paths.stream_algorithm,
            factor_paths.stream_seed,
            source.source_sha256 + tuple(
                (f"market:{name}", digest) for name, digest in sorted(market.source_sha256.items())),
            tuple(sorted(
                discount_refs
                | {reference for _currency, reference in source.model_discount_references}
                | forward_refs | fx_refs
            )),
            source.model_discount_references,
            source.scenario_discount_references,
            source.forward_references,
            source.fx_spot_bindings,
            tuple(sorted((role, resolved.selected_configuration)
                         for role, resolved in source.market_roles.items())),
            source.stream.full_factor_order,
            source.closeout_grid, factor_paths.equity_log_spots,
        )
        del rates, fx, numeraires, values, scenarios, factor_paths


def generate_ore_exposure_paths(
    source: OreExposureModelSource, market: OreExposureScenarioMarket, *,
    path_count: int | None = None, run_id: str | None = None,
    equity: EquityLgmFactor | None = None,
) -> OreExposureGeneratedPaths:
    """Generate the original complete source population."""
    return next(_iter_ore_exposure_paths(source, market, path_count=path_count,
                                        run_id=run_id, equity=equity))


def iter_ore_exposure_path_slabs(
    source: OreExposureModelSource, market: OreExposureScenarioMarket, *, path_batch_size: int,
) -> Iterator[OreExposureGeneratedPaths]:
    """Generate ordered children of the configured complete source population.

    The model fingerprint and run ID are computed once over all source path
    IDs; each child carries its own exact ordered path IDs, not a new run.
    """
    yield from _iter_ore_exposure_paths(source, market, path_batch_size=path_batch_size)


__all__ = [
    "OreExposureGeneratedPaths", "OreExposureScenarioMarket",
    "generate_ore_exposure_paths", "iter_ore_exposure_path_slabs",
]
