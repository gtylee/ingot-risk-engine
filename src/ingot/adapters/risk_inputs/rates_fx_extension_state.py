"""Reuse the aligned MarketRisk rate/FX simulation state for additional products."""
from __future__ import annotations

from typing import Mapping, Sequence

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve,
)
from ingot.adapters.risk_inputs.ore_market_risk_pricing import _simulation_market_fingerprint
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import (
    MarketRiskRatesFxValuation, MarketRiskRatesFxTrade,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    ORESensitivityMarket, OREDiscountCurveBump, OREFxSpotBump,
    bump_ore_discount_curve, bump_ore_fx_spot,
)
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_conversion import convert_zero_to_par
from ingot.sensitivity.repricing import RepricingResult
from ingot.sensitivity.types import UnsupportedSensitivityError


class AlignedRiskStates:
    """Bump the same typed, aligned node market as the validated linear scope.

    The caller supplies the subset of rate/FX factor keys that a product can
    depend on. Unchanged or unrelated factors do not rebuild its market.
    This object is deliberately separate from XML parsing and product math.
    """

    def __init__(self, aligned: MarketRiskRatesFxValuation,
                 needed_keys: Sequence[RiskFactorKey]):
        self.aligned = aligned
        self.shifts = tuple(shift for shift in aligned.scope.sensitivity.shifts
                            if shift.key in needed_keys)
        if set(needed_keys) != {shift.key for shift in self.shifts}:
            raise UnsupportedSensitivityError("extension uses risk nodes outside aligned market")
        self.tenors = {}
        for shift in aligned.scope.sensitivity.shifts:
            key = shift.key
            if key.kind in {"INDEX_CURVE", "DISCOUNT_CURVE"}:
                self.tenors.setdefault((key.kind, key.qualifier), []).append(
                    key.coordinate_value("pillar" if key.kind == "DISCOUNT_CURVE" else "tenor"))
        self.cache = {}
        self.identity = _simulation_market_fingerprint(aligned.scope.simulation_file, aligned.market)

    def coordinates(self, nodes: Mapping[RiskFactorKey, float]):
        return tuple(nodes[shift.key] for shift in self.shifts)

    def state(self, nodes: Mapping[RiskFactorKey, float]) -> ORESensitivityMarket:
        coord = self.coordinates(nodes)
        if coord in self.cache:
            return self.cache[coord]
        result = self.aligned.market
        for shift in self.shifts:
            key = shift.key
            before = self.aligned.base_nodes[key]
            difference = nodes[key] - before
            if difference == 0:
                continue
            direction = "up" if difference > 0 else "down"
            size = abs(difference) if shift.kind == "absolute" else abs(difference) / abs(before)
            if key.kind == "DISCOUNT_CURVE":
                result = bump_ore_discount_curve(result, OREDiscountCurveBump(
                    key.qualifier, key.coordinate_value("pillar"), tuple(self.tenors[(key.kind, key.qualifier)]),
                    size, shift.kind, direction))
            elif key.kind == "INDEX_CURVE":
                result = bump_ore_index_curve(result, OREIndexCurveBump(
                    key.qualifier, key.coordinate_value("tenor"), tuple(self.tenors[(key.kind, key.qualifier)]),
                    size, shift.kind, direction))
            elif key.kind == "FX_SPOT":
                if shift.fx_spot_binding is None:
                    raise UnsupportedSensitivityError("extension FX coordinate lacks its source orientation")
                result = bump_ore_fx_spot(result, OREFxSpotBump(shift.fx_spot_binding, size, shift.kind, direction))
            else:
                raise UnsupportedSensitivityError("extension state supports only aligned rate and FX coordinates")
        self.cache[coord] = result
        return result


def par_risk_trade(aligned: MarketRiskRatesFxValuation, trade_id: str,
                   trade_currency: str, raw: RepricingResult) -> MarketRiskRatesFxTrade:
    """Convert the already proved rate axes; non-rate axes pass through."""
    scope = aligned.scope
    selected = resolve_pricing_configuration(scope.request.market_config_file,
                                               scope.request.market_configuration)
    shifts = {s.key: s.size for s in scope.sensitivity.shifts
              if s.key.kind in {"DISCOUNT_CURVE", "INDEX_CURVE"}}
    by_key = {factor.shift.key: factor.delta_pnl for factor in raw.factors}
    if aligned.jacobian is None:
        if scope.par_sensitivity:
            raise UnsupportedSensitivityError("par sensitivity is configured without a conversion Jacobian")
        par_deltas = dict(by_key)
    else:
        par_deltas = convert_zero_to_par(aligned.jacobian, scope.registry,
            {key: by_key[key] for key in shifts}, shifts, shifts, selected_market=selected)
        par_deltas.update({key: value for key, value in by_key.items() if key not in shifts})
    market = aligned.market.market
    return MarketRiskRatesFxTrade(trade_id, trade_currency,
        fx_spot_conversion_factor(market.fx_spots_asof, market.base_currency, trade_currency),
        raw, par_deltas)
