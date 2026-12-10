"""Generate ORE-ordered scenario paths from explicit Exposure market inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite, log
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql
import numpy as np

from ingot.market_builders.scenario_curve_grid import ScenarioCurveGrid
from ingot.curve_views import curve_fingerprint
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions import CloseOutGrid
from ingot.ore_definitions._grid import _day_counter
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.cross_asset_paths import simulate_cross_asset_paths
from ingot.simulation.lgm import LGM1F, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint

from .ore_exposure_model import FxSpotBinding, OreExposureModelSource


@dataclass(frozen=True, slots=True)
class OreExposureScenarioMarket:
    """Prebuilt market objects indexed by their full ORE references.

    FX values are as-of spots in the source reference orientation, i.e. the
    quote currency units per base currency unit. QL term structures are read
    only and are queried by date so their own day-count clock is preserved.
    """

    asof: date
    discount_curves: Mapping[str, object]
    forward_curves: Mapping[str, object]
    fx_spots: Mapping[str, float]
    role_configurations: Mapping[str, str]
    object_provenance: Mapping[str, str]
    source_sha256: Mapping[str, str]
    scenario_curve_grid: ScenarioCurveGrid | None = None

    def __post_init__(self) -> None:
        for name in ("discount_curves", "forward_curves", "fx_spots",
                     "role_configurations", "object_provenance", "source_sha256"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        if (any(not isinstance(key, str) or not key for key in self.object_provenance)
                or any(not isinstance(value, str) or not value for value in self.object_provenance.values())
                or not self.source_sha256
                or any(not key for key in self.source_sha256)
                or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                       for value in self.source_sha256.values())):
            raise ValueError("scenario market requires object provenance and source SHA-256 identities")
        if (self.scenario_curve_grid is not None
                and self.source_sha256.get("simulationFile")
                != self.scenario_curve_grid.source_sha256):
            raise ValueError("scenario curve grid differs from the selected simulation source")


@dataclass(frozen=True, slots=True)
class OreExposureGeneratedPaths:
    """Shared paths plus ORE factor, market-role and numeraire identities."""

    scenarios: ScenarioPaths
    factor_order: tuple[str, ...]
    stream_algorithm: str
    stream_seed: int
    source_sha256: tuple[tuple[str, str], ...]
    market_references: tuple[str, ...]
    model_discount_references: tuple[tuple[str, str], ...]
    scenario_discount_references: tuple[tuple[str, str], ...]
    forward_references: tuple[tuple[str, str], ...]
    fx_spot_bindings: tuple[FxSpotBinding, ...]
    market_role_configurations: tuple[tuple[str, str], ...]
    full_factor_order: tuple[str, ...] | None = None
    closeout_grid: CloseOutGrid | None = None

    def __post_init__(self) -> None:
        full = self.factor_order if self.full_factor_order is None else tuple(self.full_factor_order)
        if full[:len(self.factor_order)] != self.factor_order or len(set(full)) != len(full):
            raise ValueError("full native factor order requires the retained factor prefix")
        object.__setattr__(self, "full_factor_order", full)
        if self.closeout_grid is not None:
            expected_dates = (self.scenarios.identity.clock_reference_date, *tuple(
                day for day in self.closeout_grid.dates
                if day > self.scenarios.identity.clock_reference_date))
            if self.scenarios.grid.calendar_dates != expected_dates:
                raise ValueError("generated ORE paths do not cover their source closeout grid")
        currencies = tuple(self.scenarios.rate_states)
        pairs = tuple(self.scenarios.fx_spots)
        expected = tuple(f"IR:{currency}" for currency in currencies)
        fx_order = tuple(f"FX:{pair.replace('/', '')}" for pair in pairs)
        if (self.factor_order != expected + fx_order
                or not self.stream_algorithm or isinstance(self.stream_seed, bool)
                or self.stream_seed < 0):
            raise ValueError("generated paths differ from the resolved ORE factor or Sobol identity")
        if (tuple(currency for currency, _ in self.model_discount_references) != currencies
                or tuple(currency for currency, _ in self.scenario_discount_references) != currencies
                or tuple(binding.model_pair for binding in self.fx_spot_bindings) != pairs
                or not self.forward_references
                or any(not key or not reference for key, reference in (
                    *self.model_discount_references, *self.scenario_discount_references,
                    *self.forward_references))):
            raise ValueError("generated paths lack ordered selected ORE curve or FX bindings")
        roles = dict(self.market_role_configurations)
        if (len(roles) != len(self.market_role_configurations)
                or not {"lgmcalibration", "fxcalibration", "simulation"}.issubset(roles)
                or any(not value for value in roles.values())):
            raise ValueError("generated paths lack selected ORE market role identities")
        expected_refs = {
            reference for _, reference in (
                *self.model_discount_references, *self.scenario_discount_references,
                *self.forward_references,
            )
        } | {binding.source_reference for binding in self.fx_spot_bindings}
        if set(self.market_references) != expected_refs or len(self.market_references) != len(expected_refs):
            raise ValueError("generated path market references differ from the resolved bindings")
        hashes = tuple(self.source_sha256)
        if (not hashes or len({key for key, _ in hashes}) != len(hashes)
                or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                       for _, value in hashes)):
            raise ValueError("generated paths require unique source SHA-256 identities")
        object.__setattr__(self, "factor_order", tuple(self.factor_order))
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "market_references", tuple(self.market_references))
        for name in ("model_discount_references", "scenario_discount_references",
                     "forward_references", "fx_spot_bindings", "market_role_configurations"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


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
        return float(self._day_counter.yearFraction(_qdate(self.reference_date), _qdate(value_date)))

    def _index(self, time: float) -> int:
        value = float(time)
        for index, candidate in enumerate(self._times):
            if abs(value - candidate) <= 1e-12:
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
    required_discount_refs = {
        reference for _currency, reference in (
            *source.model_discount_references, *source.scenario_discount_references)
    }
    required_forward_refs = {reference for _index, reference in source.forward_references}
    required_fx_refs = {item.source_reference for item in source.fx_spot_bindings}
    for reference in sorted(required_discount_refs - set(market.discount_curves)):
        raise UnsupportedInputError(f"scenario market is missing selected discount curve {reference}")
    for reference in sorted(required_forward_refs - set(market.forward_curves)):
        raise UnsupportedInputError(f"scenario market is missing selected forwarding curve {reference}")
    for reference in sorted(required_fx_refs - set(market.fx_spots)):
        raise UnsupportedInputError(f"scenario market is missing selected FX spot {reference}")
    for reference in sorted(required_discount_refs | required_forward_refs | required_fx_refs):
        if reference not in market.object_provenance:
            raise UnsupportedInputError(f"scenario market lacks source provenance for {reference}")
    return required_discount_refs, required_forward_refs, required_fx_refs


def generate_ore_exposure_paths(
    source: OreExposureModelSource,
    market: OreExposureScenarioMarket,
    *,
    path_count: int | None = None,
    run_id: str | None = None,
) -> OreExposureGeneratedPaths:
    """Generate full ordered ORE LGM/FX paths with domestic bank accounts."""
    if market.asof != source.asof:
        raise UnsupportedInputError("scenario market asof differs from ORE Exposure input")
    count = source.model.process.samples if path_count is None else path_count
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0 or count > source.model.process.samples:
        raise ValueError("scenario path count must be a positive prefix of ORE Samples")
    discount_refs, forward_refs, fx_refs = _curve_map(source, market)
    model_ref_by_currency = dict(source.model_discount_references)
    curve_views = {}
    rate_params = dict(source.rate_params)
    for currency, reference in model_ref_by_currency.items():
        curve_views[currency] = _GridCurveView(
            reference, market.discount_curves[reference], source,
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
    factor_paths = simulate_cross_asset_paths(
        spec, source.grid, source.stream, count,
        initial_rate_states={currency: 0.0 for currency in cross.currencies},
        initial_fx_spots=fx_spots,
    )
    rates = {currency: factor_paths.rate(currency) for currency in cross.currencies}
    fx = {factor.pair: np.exp(factor_paths.fx_log_spot(factor.pair))
          for factor in source.fx_factors}
    numeraires = {}
    params = rate_params
    for currency in cross.currencies:
        model = LGM1F(params[currency])
        values = np.vstack([
            model.numeraire(time, rates[currency][index], curve_views[currency])
            for index, time in enumerate(source.grid.model_times)
        ])
        values /= values[0].copy()
        numeraires[currency] = values

    curve_ids = {}
    for currency, reference in model_ref_by_currency.items():
        curve_ids[currency] = curve_fingerprint(
            curve_views[currency], source.grid.calendar_dates, source.grid.model_times)
    all_refs = discount_refs | forward_refs
    fingerprint_views = dict(curve_views)
    for reference in all_refs:
        if reference in market.discount_curves:
            curve = market.discount_curves[reference]
        else:
            curve = market.forward_curves[reference]
        if reference not in fingerprint_views:
            fingerprint_views[reference] = _GridCurveView(
                reference, curve, source, market.object_provenance[reference])
        curve_ids[reference] = curve_fingerprint(
            fingerprint_views[reference], source.grid.calendar_dates, source.grid.model_times)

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
        factor_paths.path_ids,
    )
    if source.stream.full_factor_order != source.stream.factor_order:
        content += (source.stream.full_factor_order,)
    model_spec_fingerprint = sha256(repr(content).encode("utf-8")).hexdigest()
    if run_id is not None and not run_id.strip():
        raise ValueError("scenario run_id must be nonempty")
    resolved_run_id = run_id if run_id is not None else f"ore-exposure:{model_spec_fingerprint[:24]}"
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
    return OreExposureGeneratedPaths(
        scenarios, factor_paths.factor_order, factor_paths.stream_algorithm,
        factor_paths.stream_seed,
        source.source_sha256 + tuple(
            (f"market:{name}", digest) for name, digest in sorted(market.source_sha256.items())),
        tuple(sorted(discount_refs | forward_refs | fx_refs)),
        source.model_discount_references,
        source.scenario_discount_references,
        source.forward_references,
        source.fx_spot_bindings,
        tuple(sorted((role, resolved.selected_configuration)
                     for role, resolved in source.market_roles.items())),
        source.stream.full_factor_order,
        source.closeout_grid,
    )


__all__ = [
    "OreExposureGeneratedPaths", "OreExposureScenarioMarket",
    "generate_ore_exposure_paths",
]
