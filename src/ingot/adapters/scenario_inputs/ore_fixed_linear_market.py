"""Source-selected fixed LGM/FX market with ORE's quoted-spot settlement basis."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.ore_fx_conventions import resolve_fx_value_date
from ingot.adapters.scenario_inputs.ore_exposure_lgm_market import build_ore_lgm_scenario_market
from ingot.adapters.scenario_inputs.ore_exposure_model import OreExposureModelSource
from ingot.adapters.scenario_inputs.ore_exposure_paths import (
    OreExposureScenarioMarket, generate_ore_exposure_paths,
)
from ingot.adapters.scenario_inputs.ore_exposure_sim_market_grid import resolve_ore_exposure_sim_market_grid
from ingot.errors import UnsupportedInputError
from ingot.market_types import MarketSnapshot, BuiltMarket, FXSpotConventionSpec
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


@dataclass(frozen=True, slots=True)
class OreLinearSettlementMarket(LgmScenarioMarket):
    """Convert quoted spot-settlement FX to same-day money on the moved curve.

    Raw simulated FX states and their identity remain unchanged. Only the
    conversion used for local cashflow marks and deliverable forward legs
    is settlement-normalised. This adapter is not an FX-index fixing market.
    """

    settlement_conventions: Mapping[str, FXSpotConventionSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        LgmScenarioMarket.__post_init__(self)
        conventions = dict(self.settlement_conventions)
        expected = set(self.spec.currencies) - {self.measure_currency}
        if (set(conventions) != expected or any(
                not isinstance(spec, FXSpotConventionSpec)
                or set(spec.pair) != {currency, self.measure_currency}
                for currency, spec in conventions.items())):
            raise UnsupportedInputError("settlement FX conventions must cover the source's model currency pairs")
        object.__setattr__(self, "settlement_conventions", MappingProxyType(conventions))

    def fx_spot(self, base_currency: str, quote_currency: str, value_date: date):
        base, quote = base_currency.upper(), quote_currency.upper()
        if base == quote:
            raise ValueError("FX spot requires distinct currencies")
        return self._row_vectors.vector(value_date, ("same-day-settlement-spot", base, quote),
            lambda: self._same_day_spot(base, value_date) / self._same_day_spot(quote, value_date))

    def _same_day_spot(self, currency: str, day: date):
        if currency == self.measure_currency:
            return 1.0
        settlement = resolve_fx_value_date(day, self.settlement_conventions[currency])
        return (LgmScenarioMarket.fx_spot(self, currency, self.measure_currency, day)
                * self.conditional_bond(self.measure_currency, day, settlement)
                / self.conditional_bond(currency, day, settlement))


def build_fixed_linear_market(source: OreExposureModelSource, snapshot: MarketSnapshot,
                              built: BuiltMarket, *, simulation_bytes: bytes,
                              source_hashes: Mapping[str, str]):
    """Bind independently bootstrapped raw curve references and generate once."""
    if any(descriptor.active for descriptor in source.calibration_inputs):
        raise UnsupportedInputError("fixed-linear XVA does not support active model calibration")
    if (source.asof != snapshot.asof or source.asof != built.asof
            or source.model.cross_asset.domestic_currency != snapshot.base_currency):
        raise UnsupportedInputError("fixed-linear XVA market and model valuation identities differ")
    discounts = {}
    for code, reference in (*source.model_discount_references, *source.scenario_discount_references):
        if reference != f"Yield/{code}/{snapshot.currency_discount_curves.get(code)}":
            raise UnsupportedInputError("fixed-linear XVA requires the same pricing/model/scenario discount selection")
        discounts[reference] = built.discount_curves[code]
    forwards = {}
    for index, reference in source.forward_references:
        code = index.split("-", 1)[0]
        if reference != f"Yield/{code}/{snapshot.index_forward_curves.get(index)}":
            raise UnsupportedInputError("fixed-linear XVA requires the same pricing/scenario forwarding selection")
        forwards[reference] = built.forwarding_curves[index]
    spots, conventions = {}, {}
    for binding in source.fx_spot_bindings:
        pair = binding.source_pair[:3], binding.source_pair[3:]
        if snapshot.fx_spot_references.get(pair) != binding.source_reference:
            raise UnsupportedInputError("fixed-linear XVA requires the same pricing/scenario FX selection")
        spots[binding.source_reference] = snapshot.fx_spots[pair]
        foreign = binding.model_pair[:3]
        try:
            conventions[foreign] = snapshot.fx_spot_conventions[(foreign, snapshot.base_currency)]
        except KeyError as exc:
            raise UnsupportedInputError(f"source lacks explicit FX spot settlement for {foreign}") from exc
    roles = {key: role.selected_configuration for key, role in source.market_roles.items()}
    recipe = resolve_ore_exposure_sim_market_grid(
        simulation_bytes, expected_sha256=source_hashes["simulationFile"])
    selected = OreExposureScenarioMarket(source.asof, discounts, forwards, spots, roles,
        {ref: "independently built source market" for ref in discounts | forwards | spots},
        source_hashes, recipe)
    generated = generate_ore_exposure_paths(source, selected)
    market = build_ore_lgm_scenario_market(source, selected, generated)
    pricing = OreLinearSettlementMarket(
        paths=market.paths, spec=market.spec,
        discount_curves=market.discount_curves, projection_curves=market.projection_curves,
        conditional_discount_curves=market.conditional_discount_curves,
        conditional_projection_curves=market.conditional_projection_curves,
        conditional_curve_grid=market.conditional_curve_grid,
        settlement_conventions=conventions)
    return generated, pricing
