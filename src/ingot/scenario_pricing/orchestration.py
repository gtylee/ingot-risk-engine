"""Raw ORE input to one single-curve EUR swap scenario valuation."""
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.adapters.ore_input import UnsupportedInputError, read_request
from ingot.curve_views import ContinuousCurveView
from ingot.domain import CashflowSpec, Swap
from ingot.market import (build_continuous_curve_view, build_market,
                          compile_cashflow_specs, load_market_snapshot)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_pricing import (CONTRACTUAL_PERIOD_FORWARD, FixingKey,
                                    SwapPathValues, price_swap_paths)
from ingot.simulation import (LGMParams, MultiCcyLgmParams, ScenarioPaths,
                              SimulationConfig, SimulationGrid, simulate)


@dataclass(frozen=True, slots=True)
class RawScenarioSwapRun:
    """Compiled raw inputs and scenario outputs for one EUR swap."""
    market_snapshot: MarketSnapshot
    built_market: BuiltMarket
    specs: tuple[CashflowSpec, ...]
    observed_fixings: Mapping[FixingKey, float]
    curves: Mapping[str, ContinuousCurveView]
    paths: ScenarioPaths
    values: SwapPathValues

    def __post_init__(self):
        object.__setattr__(self, "specs", tuple(self.specs))
        object.__setattr__(self, "observed_fixings", MappingProxyType(dict(self.observed_fixings)))
        object.__setattr__(self, "curves", MappingProxyType(dict(self.curves)))

    @property
    def trade_id(self) -> str:
        return self.values.trade_id

    @property
    def npv_t0(self) -> float:
        return float(self.values.values[0, 0])


def price_raw_eur_swap_scenarios(
    ore_xml,
    *,
    model_params: LGMParams,
    observation_dates: Sequence[date],
    path_count: int,
    seed: int,
    run_id: str,
    antithetic: bool = False,
) -> RawScenarioSwapRun:
    """Value one raw EUR swap on an explicit, shared EUR discount/index curve.

    This adapter reads only input/configuration files. It bootstraps one shared
    EURIBOR-6M curve, compiles contractual schedules, adds observed raw fixing
    values, unions observations with future schedule events, and then delegates
    to the pure path simulator and swap path valuer. It writes no ORE reports.
    """
    if not isinstance(model_params, LGMParams):
        raise ValueError("raw scenario valuation requires explicit immutable LGMParams")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("raw scenario valuation requires an explicit non-empty run_id")
    request = read_request(ore_xml)
    if request.context.base_currency != "EUR" or len(request.portfolio) != 1 or not isinstance(request.portfolio[0], Swap):
        raise UnsupportedInputError("raw scenario slice requires exactly one EUR swap in EUR base currency")
    trade = request.portfolio[0]
    floating = tuple(leg for leg in trade.legs if leg.leg_type == "float")
    fixed = tuple(leg for leg in trade.legs if leg.leg_type == "fixed")
    if (len(fixed) != 1 or len(floating) != 1 or fixed[0].currency != "EUR"
            or floating[0].currency != "EUR" or floating[0].index.upper() != "EUR-EURIBOR-6M"):
        raise UnsupportedInputError("raw scenario slice requires one EUR fixed and one EUR-EURIBOR-6M leg")

    snapshot = load_market_snapshot(request)
    expected_curve = snapshot.currency_discount_curves.get("EUR")
    expected_index_curve = snapshot.index_forward_curves.get("EUR-EURIBOR-6M")
    if (snapshot.currency_discount_curves != {"EUR": expected_curve}
            or snapshot.index_forward_curves != {"EUR-EURIBOR-6M": expected_curve}
            or not expected_curve or expected_index_curve != expected_curve):
        raise UnsupportedInputError(
            "raw scenario fixture must explicitly map EUR discounting and EURIBOR-6M to one curve"
        )
    market = build_market(request, snapshot)
    if set(market.discount_curves) != {"EUR"} or set(market.forwarding_curves) != {"EUR-EURIBOR-6M"}:
        raise UnsupportedInputError("raw scenario market must contain only the configured EUR discount/index curve")

    specs = compile_cashflow_specs(request)
    asof = request.context.asof
    active = tuple(spec for spec in specs if spec.pay_date > asof)
    if not active:
        raise UnsupportedInputError("raw scenario swap has no unpaid cashflows")
    if any(spec.pay_date != spec.accrual_end for spec in active):
        raise UnsupportedInputError("raw scenario slice does not support delayed payment dates")
    dates = tuple(observation_dates)
    if (any(isinstance(value, datetime) or not isinstance(value, date) for value in dates)
            or len(dates) != len(set(dates)) or any(value < asof for value in dates)):
        raise ValueError("observation_dates must be unique calendar dates on or after as-of")
    event_dates = {asof, *dates}
    for spec in active:
        event_dates.update(value for value in
                           (spec.accrual_start, spec.accrual_end, spec.pay_date, spec.fixing_date)
                           if value is not None and value >= asof)
    grid_dates = tuple(sorted(event_dates))
    if len(grid_dates) < 2:
        raise ValueError("scenario union grid must contain at least one date after as-of")

    observed: dict[FixingKey, float] = {}
    for spec in active:
        if spec.index is None or spec.fixing_date is None or spec.fixing_date > asof:
            continue
        raw_key = (spec.index, spec.fixing_date)
        value = market.fixings.get(raw_key)
        if value is None:
            raise UnsupportedInputError(
                f"missing raw historical fixing {spec.index} for {spec.fixing_date.isoformat()}"
            )
        provenance_key = f"fixing:{spec.index}:{spec.fixing_date.isoformat()}"
        origin = market.provenance.get(provenance_key, {}).get("origin")
        if origin == "implied-from-forward-curve":
            raise UnsupportedInputError(
                f"scenario path valuation requires a raw observed fixing for {spec.index} on {spec.fixing_date}"
            )
        observed[(spec.trade_id, spec.leg_no, spec.cashflow_no)] = float(value)

    curve = build_continuous_curve_view(market, "EUR", "EUR-EURIBOR-6M", grid_dates)
    model_times = tuple(curve.time_from_date(value_date) for value_date in grid_dates)
    grid = SimulationGrid(grid_dates, model_times, curve.day_counter)
    config = SimulationConfig(path_count, seed, "EUR", "EUR", "LGM", antithetic=antithetic, run_id=run_id)
    model = MultiCcyLgmParams({"EUR": model_params}, {}, ((1.0,),))
    paths = simulate(model, {"EUR": curve}, {}, grid, config)
    values = price_swap_paths(
        active, paths, {"EUR": curve}, model_params, observed_fixings=observed,
        rate_projection_convention=CONTRACTUAL_PERIOD_FORWARD,
    )
    return RawScenarioSwapRun(snapshot, market, active, observed, {"EUR": curve}, paths, values)


__all__ = ["RawScenarioSwapRun", "price_raw_eur_swap_scenarios"]
