"""Source-selected FRA and overnight marks on calibrated LGM paths."""
from __future__ import annotations

from datetime import date

import numpy as np
import QuantLib as ql

from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import price_exposure_fra_overnight_partition
from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio, source_portfolio_root,
)
from ingot.adapters.product_inputs.ore_fra_overnight import resolve_fra, resolve_overnight_swap
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_fra import price_lgm_overnight_coupon, price_lgm_fra
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate
from ingot.scenario_pricing.lgm_sticky_swap_paths import LgmStickyDateScenarioView


def price_exposure_lgm_fra(run: ExposureLinearCalibratedRun, trade_ids: tuple[str,...] | None = None):
    """Use validated deterministic source schedule and explicit floating terms.

    The deterministic adapter already rejects altered product terms and
    unsupported legs. Its cashflow dates are reused, not its projected
    floating amounts. Fixings and every future rate are resolved pathwise.
    """
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    assembly.assert_sources_unchanged()
    if trade_ids is None:
        selection=partition_exposure_portfolio(assembly)
        if not selection.kinds <= {ExposureTradeKind.FRA,ExposureTradeKind.OVERNIGHT_SWAP,ExposureTradeKind.FIXED_SWAP}:
            raise UnsupportedInputError("FRA route requires supported simple FRA or fixed/overnight terms")
        trade_ids=selection.trade_ids
    source=price_exposure_fra_overnight_partition(assembly,trade_ids)
    if (source.market.asof != assembly.asof
            or source.market.source_sha256 != assembly.source_sha256):
        raise UnsupportedInputError("validated FRA terms differ from calibrated run source")
    root=source_portfolio_root(assembly)
    trades={node.get("id"):node for node in root.findall("Trade") if node.get("id") in set(trade_ids)}
    fra_terms = {key:resolve_fra(node) for key,node in trades.items()
                 if node.findtext("TradeType")=="ForwardRateAgreement"}
    swap_terms = {key:resolve_overnight_swap(node) for key,node in trades.items()
                  if node.findtext("TradeType")=="Swap"}
    bound_history = {key:value for key,value in load_exposure_fixings(assembly).items()
                     if key[0] in market.projection_curves}
    history = {}
    for (name,day),value in bound_history.items():
        history.setdefault(name,{})[day]=value
    fixings: dict[str, LgmIndexFixings] = {}

    def fixing_source(name: str) -> LgmIndexFixings:
        if name not in fixings:
            fixings[name] = LgmIndexFixings(market, name, make_index(name), history.get(name, {}))
        return fixings[name]

    dates = market.paths.grid.calendar_dates
    shape = (len(dates), len(market.paths.path_ids))
    result = {trade_id: np.zeros(shape) for trade_id in trades}
    maturities = {trade_id: assembly.asof for trade_id in trades}
    for row in source.cashflows:
        maturities[row.trade_id] = max(maturities[row.trade_id], row.payment_date)
        if row.trade_id in fra_terms:
            terms=fra_terms[row.trade_id]
            fixing=fixing_source(terms.index_name)
            maturities[row.trade_id]=terms.end
            result[row.trade_id] += price_lgm_fra(
                market, fixing, currency=terms.currency, fixing_date=terms.fixing,
                payment_date=terms.start, accrual=terms.accrual, notional=terms.notional,
                strike=terms.strike, position=1 if terms.long else -1,
            )
            continue
        leg=swap_terms[row.trade_id][row.leg_number]
        if leg.index_name is None:
            for i, today in enumerate(dates):
                if today >= row.payment_date:
                    break
                result[row.trade_id][i] += market.cashflow_mark(
                    row.currency, row.amount_local, today, row.payment_date)
            continue
        coupon=next((item for item in leg.coupons if
            (item.start,item.end,item.payment)==(row.accrual_start,row.accrual_end,row.payment_date)),None)
        if coupon is None:
            raise UnsupportedInputError("overnight cashflow differs from its resolved source schedule")
        result[row.trade_id] += price_lgm_overnight_coupon(
            market, fixing_source(leg.index_name), currency=leg.currency,
            value_dates=coupon.value_dates, fixing_dates=coupon.fixing_dates,
            accrual=coupon.accrual,
            signed_notional=(-1 if leg.payer else 1)*leg.notional,
            gearing=1.0, spread=leg.spread, payment_date=coupon.payment, averaged=leg.averaged,
        )
    assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks(
        result, maturities, market.paths.grid.calendar_dates,
        market.paths.identity, market.paths.model_spec_fingerprint)


def price_exposure_fra_sticky_date_closeout_marks(run,trade_ids,closeout_grid):
    """Price simple FRA closeout marks using default fixing state and closeout curves."""
    trade_ids=tuple(trade_ids)
    if (not trade_ids or len(set(trade_ids))!=len(trade_ids)
            or getattr(closeout_grid,"mode",None)!="StickyDate"):
        raise UnsupportedInputError("StickyDate FRA marks require exact selected trades and source grid")
    assembly,market=run.assembly,run.calibrated_run.pricing_market
    ordinary=price_exposure_lgm_fra(run,trade_ids)
    if set(ordinary)!=set(trade_ids):
        raise UnsupportedInputError("FRA default marks do not cover selected trades")
    root=source_portfolio_root(assembly)
    trade_nodes={node.get("id"):node for node in root.findall("Trade")
                 if node.get("id") in set(trade_ids)}
    terms={tid:resolve_fra(node) for tid,node in trade_nodes.items()
           if node.findtext("TradeType")=="ForwardRateAgreement"}
    if set(terms)!=set(trade_ids):
        raise UnsupportedInputError("StickyDate FRA route supports simple FRA trades only")
    bound_history={key:value for key,value in load_exposure_fixings(assembly).items()
                   if key[0] in market.projection_curves}
    history={}
    for (name,day),value in bound_history.items():
        history.setdefault(name,{})[day]=value
    dates=market.paths.grid.calendar_dates
    row_by_date={day:row for row,day in enumerate(dates)}
    result={tid:np.zeros((len(dates),len(market.paths.path_ids)),dtype=float)
            for tid in trade_ids}
    for valuation_date,closeout_date in closeout_grid.valuation_to_close_out:
        closeout_row=row_by_date[closeout_date]
        view=LgmStickyDateScenarioView(market,closeout_date)
        for tid,contract in terms.items():
            if contract.start<=valuation_date:
                continue
            index=make_index(contract.index_name)
            fixings=LgmIndexFixings(market,contract.index_name,index,
                history.get(contract.index_name,{}),asof_update_policy="scenario_backfill",
                scenario_market=view)
            fixing_date=contract.fixing
            value=index.valueDate(ql.Date.from_date(fixing_date))
            maturity=index.maturityDate(value)
            accrual=float(index.dayCounter().yearFraction(value,maturity))
            rate=fixings.rate(valuation_date,fixing_date,pydate(value),pydate(maturity),accrual)
            denominator=1.0+contract.accrual*rate
            if np.any(denominator<=0):
                raise UnsupportedInputError("FRA closeout advance-settlement denominator is not positive")
            amount=(1 if contract.long else -1)*contract.notional*contract.accrual*\
                   (rate-contract.strike)/denominator
            result[tid][closeout_row]=view.cashflow_mark(
                contract.currency,amount,valuation_date,contract.start)
    assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks(result,ordinary.maturity_by_trade,dates,
        market.paths.identity,market.paths.model_spec_fingerprint)
