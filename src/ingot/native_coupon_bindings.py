"""Native exact-event coupon bindings independent of the priced instrument."""
from __future__ import annotations

from datetime import date
from typing import Mapping
from math import isfinite

import numpy as np

from ingot.cashflows.native_path_book import OvernightPathCoupon

from ingot.conventions.registry import IndexConventionRegistry
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.gaussian_lgm2_market import GaussianLgm2ScenarioMarket
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.scenario_pricing.lgm_swap_paths import (
    IndexPeriod, IndexBackfill, LgmCouponPathBindings, LgmSwapPathBindings,
)


def _require_index_conventions(market, conventions):
    if not isinstance(market,(LgmScenarioMarket,GaussianLgm2ScenarioMarket)) or not isinstance(conventions,IndexConventionRegistry):
        raise TypeError("typed native coupon market/index conventions required")
    if market.paths.index_convention_identity != conventions.identity:
        raise ValueError("bound index convention registry differs from native scenario source")


def native_swap_fixing_days(trades, conventions: IndexConventionRegistry = IndexConventionRegistry()) -> dict[tuple[str, int], int]:
    """Resolve explicit or native index fixing lags on each swap leg."""
    return {
        (trade.trade_id, number): (
            leg.fixing_days if leg.fixing_days_explicit else conventions.make(leg.index).fixingDays())
        for trade in trades if isinstance(trade, Swap)
        for number, leg in enumerate(trade.legs, 1) if leg.leg_type == "float"
    }


def bind_native_coupon_paths(
    flows: tuple[CashflowSpec, ...], market: LgmScenarioMarket, *,
    fixing_days_by_leg: Mapping[tuple[str, int], int],
    fixings: Mapping[tuple[str, date], float],
    today_fixing: str,
    index_conventions: IndexConventionRegistry = IndexConventionRegistry(),
) -> LgmCouponPathBindings:
    """Bind one coupon ledger to the existing shared exact-event LGM state.

    The market is built once for the full portfolio (including principal or
    FX payment events). Either bond or swap coupons may bind to that state;
    no new simulation is performed. Past fixings are explicit and today's
    forecast, if selected, is frozen once on the t0 market. Future fixings
    are observed on their own exact grid date, not a later update.
    """
    _require_index_conventions(market,index_conventions)
    if not isinstance(fixing_days_by_leg, Mapping) or not isinstance(fixings, Mapping):
        raise TypeError("native coupon fixing policies require explicit mappings")
    if today_fixing not in {"historical", "projected"}:
        raise ValueError("today fixing must be historical or projected")
    flows = tuple(flows)
    if not flows or any(not isinstance(flow, CashflowSpec) for flow in flows):
        raise ValueError("native coupon binding requires compiled CashflowSpec rows")
    if len({(f.trade_id, f.leg_no, f.cashflow_no) for f in flows}) != len(flows):
        raise ValueError("native coupon cashflow keys must be unique")
    asof = market.paths.identity.clock_reference_date
    indices, leg_days, periods, backfills, observed = {}, {}, {}, {}, {}
    all_legs = {(flow.trade_id, flow.leg_no) for flow in flows if flow.index is not None}
    live_legs = {(flow.trade_id, flow.leg_no) for flow in flows
                 if flow.index is not None and flow.pay_date > asof}
    if (not live_legs <= fixing_days_by_leg.keys() or not fixing_days_by_leg.keys() <= all_legs
            or any(type(value) is not int or value < 0 for value in fixing_days_by_leg.values())):
        raise ValueError("fixing-day settings must cover live floating coupon legs explicitly")
    grid_dates = set(market.paths.grid.calendar_dates)
    fixing_periods = {}
    for flow in flows:
        if flow.pay_date <= asof:
            continue
        if flow.currency not in market.discount_curves or flow.pay_date not in grid_dates:
            raise ValueError("live coupon currency/payment date is missing from shared LGM market")
        if flow.index is None:
            continue
        name, fixing = flow.index, flow.fixing_date
        if name not in indices:
            index_spec = index_conventions.resolve(name)
            if index_spec.overnight:
                raise UnsupportedAnalyticsError("native LGM overnight path coupons are not yet supported")
            if index_spec.currency != flow.currency:
                raise ValueError("live coupon index currency differs from its payment currency")
            indices[name] = index_conventions.make(name)
        if name not in market.projection_curves or market.projection_curves[name].currency != flow.currency:
            raise ValueError("live coupon index has no matching shared projection role")
        if (flow.index_value_date is None or flow.index_maturity_date is None
                or flow.index_accrual is None or fixing is None or fixing > flow.pay_date):
            raise ValueError("floating coupon requires explicit resolved index period and fixing date")
        leg_days[(flow.trade_id, flow.leg_no)] = fixing_days_by_leg[(flow.trade_id, flow.leg_no)]
        period = IndexPeriod(flow.index_value_date, flow.index_maturity_date, flow.index_accrual)
        fixing_key = (name, fixing)
        if fixing_periods.setdefault(fixing_key, period) != period:
            raise ValueError("shared native coupon fixing has conflicting index periods")
        if fixing <= asof:
            key = fixing_key
            if fixing == asof and today_fixing == "projected":
                if key not in observed:
                    observed[key] = float(market.forward_rate(
                        name, asof, period.value_date, period.maturity_date, period.accrual)[0])
            else:
                if key not in fixings:
                    raise ValueError(f"missing historical swap fixing: {key}")
                value = fixings[key]
                if isinstance(value, bool) or not isfinite(float(value)):
                    raise ValueError("historical native coupon fixing must be finite")
                observed[key] = float(value)
        else:
            if fixing not in grid_dates:
                raise ValueError("future coupon fixing is missing from shared exact LGM event grid")
            key = (flow.trade_id, flow.leg_no, flow.cashflow_no)
            periods[key] = period
            backfills[key] = IndexBackfill(fixing, fixing, period)
    return LgmCouponPathBindings(
        market, flows, indices, leg_days, observed, periods, backfills,
        AsOfFixingTreatment.RESOLVED_AT_T0)


def select_native_coupon_bindings(
    bindings: LgmCouponPathBindings, *, flows: tuple[CashflowSpec, ...],
    as_swaps: bool = False,
) -> LgmCouponPathBindings:
    """Take an exact product subset of one already-bound portfolio ledger.

    The subset retains the identical market object, observed fixing values,
    projection periods and exact-event backfills. A projected t0 fixing is
    never independently recalculated by different product pricers. Caller
    supplies the original rows in their original relative order; modified
    or reordered contributions require a newly validated combined binding.
    """
    if not isinstance(bindings, LgmCouponPathBindings) or type(as_swaps) is not bool:
        raise TypeError("resolved coupon bindings and explicit swap selection required")
    bindings.require_term_only()
    flows = tuple(flows)
    if not flows or any(not isinstance(row, CashflowSpec) for row in flows):
        raise ValueError("coupon subset requires nonempty compiled rows")
    keys = {(row.trade_id, row.leg_no, row.cashflow_no) for row in flows}
    if len(keys) != len(flows):
        raise ValueError("coupon subset cashflow keys must be unique")
    original = tuple(row for row in bindings.cashflows
                     if (row.trade_id, row.leg_no, row.cashflow_no) in keys)
    if original != flows:
        raise ValueError("coupon subset must preserve exact bound rows and order")
    asof = bindings.market.paths.identity.clock_reference_date
    live = tuple(row for row in flows if row.index is not None and row.pay_date > asof)
    names = {row.index for row in live}
    leg_keys = {(row.trade_id, row.leg_no) for row in live}
    fixing_keys = {(row.index, row.fixing_date) for row in live}
    selected_type = LgmSwapPathBindings if as_swaps else LgmCouponPathBindings
    return selected_type(
        market=bindings.market, cashflows=flows,
        ibor_indices={key:value for key,value in bindings.ibor_indices.items() if key in names},
        fixing_days_by_leg={key:value for key,value in bindings.fixing_days_by_leg.items() if key in leg_keys},
        observed_fixings={key:value for key,value in bindings.observed_fixings.items() if key in fixing_keys},
        index_periods={key:value for key,value in bindings.index_periods.items() if key in keys},
        index_backfills={key:value for key,value in bindings.index_backfills.items() if key in keys},
        asof_fixing_treatment=bindings.asof_fixing_treatment,
    )


def bind_native_swap_paths(
    flows: tuple[CashflowSpec, ...], market: LgmScenarioMarket, *,
    fixing_days_by_leg: Mapping[tuple[str, int], int],
    fixings: Mapping[tuple[str, date], float], today_fixing: str,
    index_conventions: IndexConventionRegistry = IndexConventionRegistry(),
    overnight_coupons: tuple[OvernightPathCoupon,...] = (),
) -> LgmSwapPathBindings:
    """Ordinary swap source uses the shared term ledger plus exact daily history.

    Financing continues to use the term-only portfolio binder; there is no
    newly implied overnight or custom-index funding/security product support.
    """
    _require_index_conventions(market,index_conventions)
    if today_fixing not in {"historical","projected"}:
        raise ValueError("today fixing must be historical or projected")
    if not isinstance(fixing_days_by_leg,Mapping) or not isinstance(fixings,Mapping):
        raise TypeError("native coupon fixing policies require explicit mappings")
    flows,overnight = tuple(flows),tuple(overnight_coupons)
    if any(not isinstance(c,OvernightPathCoupon) for c in overnight):
        raise TypeError("compiled overnight path coupons required")
    term_legs={(f.trade_id,f.leg_no) for f in flows if f.index is not None}
    if not overnight:
        bound=bind_native_coupon_paths(flows,market,fixing_days_by_leg=fixing_days_by_leg,
            fixings=fixings,today_fixing=today_fixing,index_conventions=index_conventions)
        return select_native_coupon_bindings(bound,flows=flows,as_swaps=True)
    term_fields={}
    if flows:
        bound=bind_native_coupon_paths(flows,market,
            fixing_days_by_leg={k:v for k,v in fixing_days_by_leg.items() if k in term_legs},
            fixings=fixings,today_fixing=today_fixing,index_conventions=index_conventions)
        term_fields={k:getattr(bound,k) for k in ("ibor_indices","fixing_days_by_leg",
                     "observed_fixings","index_periods","index_backfills")}
    else:
        term_fields={k:{} for k in ("ibor_indices","fixing_days_by_leg","observed_fixings",
                                    "index_periods","index_backfills")}
    asof=market.paths.identity.clock_reference_date
    history={}
    for coupon in overnight:
        if coupon.pay_date <= asof:
            continue
        for i,fixing in enumerate(coupon.fixing_dates):
            if fixing > asof:
                break
            key=(coupon.index,fixing)
            if key in history:
                continue
            if fixing==asof and today_fixing=="projected":
                values=market.forward_rate(coupon.index,asof,coupon.value_dates[i],
                                            coupon.value_dates[i+1],coupon.weights[i])
                if not np.all(values==values[0]):
                    raise ValueError("projected asof overnight fixing differs across paths")
                history[key]=float(values[0])
            else:
                if key not in fixings:
                    raise ValueError(f"missing historical overnight fixing: {key}")
                history[key]=fixings[key]
    return LgmSwapPathBindings(market=market,cashflows=flows,**term_fields,
        asof_fixing_treatment=AsOfFixingTreatment.RESOLVED_AT_T0,
        overnight_coupons=overnight,overnight_observed_fixings=history)


__all__ = ["native_swap_fixing_days", "bind_native_coupon_paths", "select_native_coupon_bindings",
           "bind_native_swap_paths"]
