"""Raw ORE input to one single-curve EUR swap scenario valuation."""
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType
from typing import Mapping, Sequence
import json
import numpy as np

from ingot.adapters.ore_input import read_request
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.calibration import CalibrationResult
from ingot.adapters.lgm_calibration_input import to_lgm_params
from ingot.domain import CashflowSpec, Swap
from ingot.market import (build_continuous_curve_view, build_model_clock_discount_views,
                          compile_cashflow_specs)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_pricing import (CONTRACTUAL_PERIOD_FORWARD, FixingKey,
                                    SwapPathValues, price_swap_paths)
from ingot.simulation import (LGMParams, MultiCcyLgmParams, ScenarioPaths,
                              SimulationConfig, SimulationGrid, simulate)
from ingot.collateral import (CollateralizedCloseoutPaths, GapCashflowPaths,
                              PaidCashflowLedger)
from ingot.exposure import DeflatedExposureProfiles, NumerairePaths, TradeMarkCube
from ingot.exposure.closeout import CloseoutCreditAdjustment, DeflatedCloseoutPaths
from ingot.lifecycle import CashflowId


@dataclass(frozen=True, slots=True)
class RawScenarioSwapRun:
    """Compiled raw inputs and scenario outputs for one EUR swap."""
    market_snapshot: MarketSnapshot
    built_market: BuiltMarket
    specs: tuple[CashflowSpec, ...]
    observed_fixings: Mapping[FixingKey, float]
    curves: Mapping[str, ContinuousCurveView | ModelClockCurveView]
    paths: ScenarioPaths
    values: SwapPathValues
    calibration_result: CalibrationResult | None = None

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
    model_params: LGMParams | None = None,
    observation_dates: Sequence[date],
    path_count: int,
    seed: int,
    run_id: str,
    antithetic: bool = False,
    calibration_result: CalibrationResult | None = None,
) -> RawScenarioSwapRun:
    """Value one raw EUR swap on an explicit, shared EUR discount/index curve.

    This adapter reads only input/configuration files. It bootstraps one shared
    EURIBOR-6M curve, compiles contractual schedules, adds observed raw fixing
    values, unions observations with future schedule events, and then delegates
    to the pure path simulator and swap path valuer. It writes no ORE reports.
    """
    if (isinstance(model_params, LGMParams) == isinstance(calibration_result, CalibrationResult)):
        raise ValueError("raw scenario valuation requires exactly one manual model or calibrated result")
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
    market = build_source_bound_market(request, snapshot)
    if set(market.discount_curves) != {"EUR"} or set(market.forwarding_curves) != {"EUR-EURIBOR-6M"}:
        raise UnsupportedInputError("raw scenario market must contain only the configured EUR discount/index curve")

    specs = compile_cashflow_specs(request, index_overrides=snapshot.index_overrides)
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

    curve = (build_model_clock_discount_views(market, ("EUR",), grid_dates)["EUR"]
             if calibration_result is not None else
             build_continuous_curve_view(market, "EUR", "EUR-EURIBOR-6M", grid_dates))
    model_times = tuple(curve.time_from_date(value_date) for value_date in grid_dates)
    grid = SimulationGrid(grid_dates, model_times, curve.day_counter)
    if calibration_result is not None:
        model_params = to_lgm_params(calibration_result, simulation_curve=curve,
                                     simulation_grid=grid)
    config = SimulationConfig(path_count, seed, "EUR", "EUR", "LGM", antithetic=antithetic, run_id=run_id)
    model = MultiCcyLgmParams({"EUR": model_params}, {}, ((1.0,),))
    paths = simulate(model, {"EUR": curve}, {}, grid, config)
    values = price_swap_paths(
        active, paths, {"EUR": curve}, model_params, observed_fixings=observed,
        rate_projection_convention=CONTRACTUAL_PERIOD_FORWARD,
    )
    return RawScenarioSwapRun(snapshot, market, active, observed, {"EUR": curve}, paths, values,
                              calibration_result)


@dataclass(frozen=True, slots=True)
class CalibratedRawXvaRun:
    """One raw calibrated swap and identified, synthetic-credit XVA artifacts."""
    scenario: RawScenarioSwapRun
    marks: TradeMarkCube
    numeraires: NumerairePaths
    exposure_profiles: DeflatedExposureProfiles
    paid_ledger: PaidCashflowLedger
    gap_cashflows: GapCashflowPaths
    raw_closeout: CollateralizedCloseoutPaths
    deflated_closeout: DeflatedCloseoutPaths
    credit_adjustment: CloseoutCreditAdjustment


def price_raw_calibrated_eur_swap_xva(
    ore_xml,
    *,
    swaption_quote_file,
    quote_specs,
    convention,
    kappa: float,
    observation_dates: Sequence[date],
    default_dates: Sequence[date],
    closeout_dates: Sequence[date],
    margin_observation_dates: Sequence[date] = (),
    path_count: int,
    seed: int,
    run_id: str,
    credit,
    counterparty_obligor: str,
    own_obligor: str,
) -> CalibratedRawXvaRun:
    """Calibrate one raw EUR swap, then integrate one uncollateralized netting set.

    Credit survival and recovery are supplied synthetic inputs. Margin dates
    join the observation grid, but no collateral calls occur in this slice.
    Paid cashflows inside (default, closeout] accumulate by N(tau)/N(payment)
    before the closeout value is divided once by N(tau).
    """
    from pathlib import Path
    from ingot.calibration import (LGMCalibrationSpec, SwaptionConvention,
                                   calibrate_lgm, compile_instrument,
                                   parse_ore_swaption_quotes, source_curve_digest)
    from ingot.collateral import (CloseoutSchedule, CsaTerms, GapCashflowAccumulationFactors,
                                  MarginEventSchedule, PaidCashflowLedger,
                                  accumulate_gap_cashflows, collateralized_closeout_from_raw_marks)
    from ingot.exposure import (CreditInputs, NettingAssignments, aggregate_exposures,
                                deflate_marks, numeraire_paths_from_scenario)
    from ingot.exposure.closeout import deflate_closeout_paths
    from ingot.exposure.lifecycle_credit import BoundNettingCredit, integrate_bound_closeout_credit
    from ingot.scenario_pricing import to_trade_mark_cube

    source_input = Path(ore_xml)
    quote_input = Path(swaption_quote_file)
    if source_input.is_symlink() or quote_input.is_symlink():
        raise ValueError("raw swap and quote input files cannot be symlinks")
    source = source_input.resolve()
    quote_file = quote_input.resolve()
    if not quote_file.is_file() or quote_file.parent != source.parent:
        raise ValueError("raw swaption quote file must be a regular file beside ore.xml")
    if not isinstance(convention, SwaptionConvention) or convention.model_day_count != "ACT/365F":
        raise ValueError("calibration convention must use the explicit ACT/365F model clock")
    if not isinstance(credit, CreditInputs):
        raise TypeError("explicit typed synthetic credit inputs are required")
    if not credit.provenance.startswith("synthetic:"):
        raise ValueError("this raw XVA slice requires explicitly labelled synthetic credit")
    defaults, closes = tuple(default_dates), tuple(closeout_dates)
    schedule = CloseoutSchedule(defaults, closes)
    request = read_request(source)
    snapshot = load_market_snapshot(request)
    market = build_source_bound_market(request, snapshot)
    curve = build_model_clock_discount_views(market, ("EUR",), (market.asof,))["EUR"]
    quotes = parse_ore_swaption_quotes(quote_file, market.asof, tuple(quote_specs), curve, convention)
    instruments = tuple(compile_instrument(q, market.asof, curve, convention) for q in quotes)
    calibration_spec = LGMCalibrationSpec(market.asof, kappa, "ACT/365F",
                                          source_curve_digest(curve), quadrature_order=32,
                                          bracket_steps=40)
    calibration = calibrate_lgm(instruments, calibration_spec, curve)
    if not calibration.success:
        raise ValueError(f"raw LGM calibration failed: {calibration.status}")
    all_observations = tuple(sorted(set(observation_dates) | set(defaults)
                                    | set(closes) | set(margin_observation_dates)))
    scenario = price_raw_eur_swap_scenarios(
        source, calibration_result=calibration, observation_dates=all_observations,
        path_count=path_count, seed=seed, run_id=run_id,
    )
    return _assemble_uncollateralized_xva(scenario, request, credit, defaults, closes,
                                         path_count, run_id, counterparty_obligor, own_obligor)

def _assemble_uncollateralized_xva(scenario, request, credit, defaults, closes,
                                   path_count, run_id, counterparty_obligor, own_obligor):
    from ingot.collateral import (CloseoutSchedule, CsaTerms, GapCashflowAccumulationFactors,
                                  MarginEventSchedule, accumulate_gap_cashflows,
                                  collateralized_closeout_from_raw_marks)
    from ingot.exposure import (NettingAssignments, aggregate_exposures, deflate_marks,
                                numeraire_paths_from_scenario)
    from ingot.exposure.closeout import deflate_closeout_paths
    from ingot.exposure.lifecycle_credit import BoundNettingCredit, integrate_bound_closeout_credit
    from ingot.scenario_pricing import to_trade_mark_cube
    schedule = CloseoutSchedule(defaults, closes)
    trade = request.portfolio[0]
    marks = to_trade_mark_cube(scenario.values, trade.trade_id)
    numeraires = numeraire_paths_from_scenario(scenario.paths, "EUR")
    assignments = NettingAssignments((trade.trade_id,), (trade.netting_set,))
    profiles = aggregate_exposures(deflate_marks(marks, numeraires), assignments)[trade.netting_set]
    if credit.dates != (request.context.asof,) + defaults:
        raise ValueError("credit dates must match asof and exact default events")
    bound = BoundNettingCredit(trade.netting_set, "EUR", scenario.paths.identity,
                               counterparty_obligor, own_obligor, credit)
    grid_dates = scenario.paths.grid.calendar_dates
    date_index = {value_date: i for i, value_date in enumerate(grid_dates)}
    coupon_details = dict(scenario.values.paid_coupon_cashflows)
    paid_specs = tuple(sorted(scenario.specs,
                             key=lambda spec: (spec.pay_date, spec.trade_id,
                                               spec.leg_no, spec.cashflow_no)))
    payment_dates = tuple(spec.pay_date for spec in paid_specs)
    payment_ids = tuple(json.dumps((spec.trade_id, spec.leg_no, spec.cashflow_no),
                                   ensure_ascii=False, separators=(",", ":"))
                        for spec in paid_specs)
    cashflow_ids = tuple(CashflowId(spec.trade_id, spec.leg_no, spec.cashflow_no)
                         for spec in paid_specs)
    if len(set(cashflow_ids)) != len(cashflow_ids):
        raise ValueError("duplicate CashflowId in scenario paid coupons")
    if set(coupon_details) != {(spec.trade_id, spec.leg_no, spec.cashflow_no)
                              for spec in paid_specs}:
        raise ValueError("pathwise paid coupon ledger does not cover every active cashflow")
    for day in set(payment_dates):
        # Validate the summed signed coupon amounts against the path pricer's
        # already-paid date row, preserving each contractual cashflow identity.
        rows = np.asarray([coupon_details[(spec.trade_id, spec.leg_no, spec.cashflow_no)]
                           for spec in paid_specs if spec.pay_date == day])
        if not np.allclose(rows.sum(axis=0), scenario.values.paid_cashflows[date_index[day]],
                           rtol=0.0, atol=1e-10):
            raise ValueError("per-coupon paid ledger differs from signed pathwise cashflows")
    ledger = PaidCashflowLedger(
        f"{run_id}:paid", trade.netting_set, payment_ids, payment_dates,
        tuple(coupon_details[(spec.trade_id, spec.leg_no, spec.cashflow_no)]
              for spec in paid_specs), "EUR", scenario.paths.identity.path_ids,
        scenario.paths.identity,
    )
    num = scenario.paths.numeraires["EUR"]
    factors = tuple(tuple(tuple(float(num[date_index[close], p] / num[date_index[pay], p])
                                 for p in range(path_count))
                          for pay in payment_dates) for close in closes)
    accumulation = GapCashflowAccumulationFactors(
        ledger.ledger_id, "lgm-numeraire-ratio-at-closeout", ledger.payment_ids,
        defaults, closes, factors, "EUR", scenario.paths.identity.path_ids,
        scenario.paths.identity,
    )
    gap = accumulate_gap_cashflows(ledger, schedule, accumulation)
    margin = MarginEventSchedule(grid_dates, ())
    raw_closeout = collateralized_closeout_from_raw_marks(
        marks, assignments, trade.netting_set, margin, schedule, gap,
        CsaTerms(currency="EUR"), expected_identity=scenario.paths.identity,
    )
    cp = bound.credit
    from ingot.exposure.closeout import DefaultProbabilityIncrements
    cp_increments = DefaultProbabilityIncrements(defaults,
        tuple(a - b for a, b in zip(cp.counterparty_survival, cp.counterparty_survival[1:])),
        counterparty_obligor, "counterparty", scenario.paths.identity)
    own_increments = DefaultProbabilityIncrements(defaults,
        tuple(a - b for a, b in zip(cp.own_survival, cp.own_survival[1:])),
        own_obligor, "own", scenario.paths.identity)
    deflated = deflate_closeout_paths(raw_closeout, numeraires, cp_increments, own_increments)
    adjustment = integrate_bound_closeout_credit(raw_closeout, numeraires, bound)
    return CalibratedRawXvaRun(scenario, marks, numeraires, profiles, ledger, gap,
                                raw_closeout, deflated, adjustment)


__all__ = ["RawScenarioSwapRun", "CalibratedRawXvaRun",
           "price_raw_eur_swap_scenarios", "price_raw_calibrated_eur_swap_xva"]
