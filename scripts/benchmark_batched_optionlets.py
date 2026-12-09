"""Exact same-source NumPy/Torch/independent QuantLib rate/FX optionlet benchmark.

Development harness; use the optional Torch and test environments. The
QuantLib reference independently constructs instruments from this maintained
synthetic source's contract dates/terms, then relinks its explicit discount
curves and optionlet volatility quotes for every target market. No INGOT
resolved pricing arithmetic or heldback oracle outputs enter that reference.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from math import exp
from pathlib import Path
from time import perf_counter

import numpy as np
import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.market_risk.batched_exact import prepare_batched_exact, reprice_batched_exact
from ingot.market_risk.batched_bridge import run_batched_market_risk
from ingot.market_risk.exact_reference import weighted_var_es
from ingot.numerical.backend import NumericalBackend
from ingot.risk_factors.native_keys import native_zero_node_factor
from tests.unit.market_risk.test_batched_optionlets import mixed_source
from tests.unit.market_risk.test_gradient_surrogate import make_batch


def timed(action):
    started = perf_counter()
    result = action()
    return result, perf_counter()-started


@contextmanager
def native_settings(asof):
    settings = ql.Settings.instance()
    old = settings.evaluationDate, settings.enforcesTodaysHistoricFixings, ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = ql.Date.from_date(asof)
        settings.enforcesTodaysHistoricFixings = True
        ql.IborCoupon.createIndexedCoupons()
        yield
    finally:
        settings.evaluationDate, settings.enforcesTodaysHistoricFixings, at_par = old
        (ql.IborCoupon.createAtParCoupons if at_par else ql.IborCoupon.createIndexedCoupons)()


class IndependentQlBook:
    """Pinned synthetic four-product source; rebuild market, independently price.

    Handles are relinked but instrument schedules are compiled once here too.
    The source fixture is deliberately simple future term LIBOR coupons with
    MF/Forward calendars, no current/historical fixing or stub. The unit
    suite separately exercises more complicated historical/irregular cases.
    """

    def __init__(self, source, plan):
        self.source = source
        self.plan = plan
        self.config = source["market_configuration"]
        self.asof = source["context"].asof
        self.reporting = source["context"].base_currency
        positions = {key:j for j,key in enumerate(plan.factor_keys)}
        self.curves = {}
        for curve in source["market"].curves:
            days = tuple(ql.Date.from_date(day) for day,_ in curve.knots)
            dc = day_counter(curve.day_count)
            times = tuple(dc.yearFraction(days[0],day) for day in days[1:])
            cols = tuple(positions[native_zero_node_factor(curve.curve_id,day)]
                         for day,_ in curve.knots[1:])
            self.curves[curve.curve_id] = (ql.RelinkableYieldTermStructureHandle(),days,dc,times,cols)
        self.vols = {
            quote.definition.key: (ql.SimpleQuote(quote.volatility), positions[quote.definition.key])
            for quote in source["optionlet_vols"].values()}
        self.spots = {frozenset((quote.base_currency,quote.quote_currency)):
                      (quote,positions[quote.definition.key]) for quote in source["spots"]}
        self._link(np.asarray(plan.base_values))
        swap, fx, *caps = source["portfolio"].trades
        self.fx = fx
        legs = []
        for leg in swap.legs:
            assert leg.convention == leg.term_convention == "MF" and leg.schedule_rule == "Forward"
            schedule, calendar = self._schedule(leg.start,leg.end,leg.tenor,leg.calendar)
            if leg.leg_type == "fixed":
                legs.append(ql.FixedRateLeg(schedule,day_counter(leg.day_count),
                    [leg.notional],[leg.fixed_rate],ql.ModifiedFollowing,paymentCalendar=calendar,
                    paymentLag=leg.payment_lag))
            else:
                index = make_index(leg.index,forwarding_curve=self._projection(leg.index))
                legs.append(ql.IborLeg([leg.notional],schedule,index,day_counter(leg.day_count),
                    ql.ModifiedFollowing,[leg.fixing_days],[1.],[leg.spread],
                    paymentCalendar=calendar,paymentLag=leg.payment_lag,withIndexedCoupons=True))
        self.swap = ql.Swap(legs,[leg.payer for leg in swap.legs])
        self.swap.setPricingEngine(ql.DiscountingSwapEngine(self._discount(self.reporting)))
        self.caps = []
        for trade in caps:
            assert trade.convention == trade.term_convention == "MF"
            vol = source["optionlet_vols"][trade.trade_id]
            schedule,calendar = self._schedule(trade.start,trade.end,trade.index_period,trade.calendar)
            index = make_index(trade.index,forwarding_curve=self._projection(trade.index))
            leg = ql.IborLeg([trade.notional],schedule,index,day_counter(trade.coupon_day_count),
                ql.ModifiedFollowing,[trade.fixing_days],[trade.gearing],[trade.spread],
                paymentCalendar=calendar,withIndexedCoupons=True)
            instrument = ql.Cap(leg,[trade.strike]) if trade.option_type == "cap" else ql.Floor(leg,[trade.strike])
            surface = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
                ql.Date.from_date(self.asof),ql.NullCalendar(),ql.Unadjusted,
                ql.QuoteHandle(self.vols[vol.definition.key][0]),day_counter(vol.day_count),ql.Normal))
            instrument.setPricingEngine(ql.BachelierCapFloorEngine(self._discount(trade.currency),surface))
            self.caps.append((trade,instrument))

    def _schedule(self,start,end,tenor,calendar_name):
        calendar = resolve_calendar(calendar_name)
        return ql.Schedule(ql.Date.from_date(start),ql.Date.from_date(end),ql.Period(tenor),
            calendar,ql.ModifiedFollowing,ql.ModifiedFollowing,ql.DateGeneration.Forward,False),calendar

    def _discount(self,currency):
        return self.curves[self.config.discount_curves[currency]][0]

    def _projection(self,index):
        return self.curves[self.config.projection_curves[index]][0]

    def _link(self,row):
        for handle,days,dc,times,cols in self.curves.values():
            handle.linkTo(ql.DiscountCurve(days,[1.,*(exp(-row[j]*t)
                for j,t in zip(cols,times,strict=True))],dc))
        for quote,col in self.vols.values():
            quote.setValue(float(row[col]))

    def _convert(self,currency,row):
        if currency == self.reporting:
            return 1.
        quote,col = self.spots[frozenset((currency,self.reporting))]
        return row[col] if quote.quote_currency == self.reporting else 1./row[col]

    def price(self,row):
        self._link(row)
        fx = self.fx
        delivery = ql.Date.from_date(fx.maturity)
        fx_npv = (fx.bought_amount*self._discount(fx.bought_currency).discount(delivery)*self._convert(fx.bought_currency,row)
                  - fx.sold_amount*self._discount(fx.sold_currency).discount(delivery)*self._convert(fx.sold_currency,row))
        return (self.swap.NPV(),float(fx_npv),*(trade.position*instrument.NPV()
                                             for trade,instrument in self.caps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes",nargs="+",type=int,default=[2000,10000])
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    (book,source),resolve_seconds=timed(mixed_source)
    plan,compile_seconds=timed(lambda:prepare_batched_exact(**source))
    output={"scope":"same prior-close USD IRS/FX/normal cap/floor P shock source; actual finite float64",
            "trade_ids":plan.trade_ids,"optionlets":plan.optionlet_count,"factors":len(plan.factor_keys),
            "source_seconds":resolve_seconds,"compile_seconds":compile_seconds,"plan_identity":plan.identity,
            "axis_identity":plan.risk_axis.identity,"numpy":np.__version__,"quantlib":ql.__version__,
            "cases":{}}
    torch_start=perf_counter()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output["torch_initialization_seconds"]=perf_counter()-torch_start
    output["torch"]=torch.__version__
    output["torch_threads"]=torch.get_num_threads()
    backends=(NumericalBackend.numpy(),NumericalBackend.torch("cpu"))
    with native_settings(source["context"].asof):
        native,native_compile=timed(lambda:IndependentQlBook(source,plan))
        actual_base=np.asarray(native.price(np.asarray(plan.base_values)))
        output["native_compile_seconds"]=native_compile
        output["native_base"]=actual_base.tolist()
        for n in args.sizes:
            batch=make_batch(book,f"holdout-{n}",n,9500+n,stress=True)
            rows=batch.scenario_value_matrix()
            reference,ql_seconds=timed(lambda:np.asarray([native.price(row) for row in rows]))
            scalar,scalar_seconds=timed(lambda:book.exact_risk(batch,(.99,.999)))
            ql_portfolio=reference.sum(axis=1)
            ql_losses=actual_base.sum()-ql_portfolio
            exact_tail=tuple(weighted_var_es(ql_losses,batch.weights,c) for c in (.99,.999))
            record={"digest":batch.digest,"native_seconds":ql_seconds,
                    "scalar_resolved_seconds":scalar_seconds,
                    "scalar_max_npv_difference":float(np.max(np.abs(scalar.npvs-ql_portfolio))),
                    "native_tail":{str(t.confidence):[t.var,t.expected_shortfall] for t in exact_tail},
                    "backends":{}}
            for backend in backends:
                risk,risk_seconds=timed(lambda:run_batched_market_risk(
                    plan,batch,(.99,.999),optionlet_backend=backend))
                raw,raw_seconds=timed(lambda:reprice_batched_exact(
                    plan,batch.scenario_ids,batch.factor_keys,rows,base_id=batch.base_id,
                    optionlet_backend=backend,return_trade_npvs=True))
                np.testing.assert_allclose(raw.trade_npvs.array,reference,atol=2e-7,rtol=2e-12)
                np.testing.assert_allclose(raw.base_trade_npvs.array,actual_base,atol=2e-7,rtol=2e-12)
                np.testing.assert_allclose(risk.npvs,ql_portfolio,atol=6e-7,rtol=2e-12)
                np.testing.assert_allclose(risk.losses,ql_losses,atol=6e-7,rtol=2e-12)
                report={"typed_risk_seconds":risk_seconds,"raw_with_trade_seconds":raw_seconds,
                        "slab_rows":raw.slab_rows,
                        "max_trade_difference":float(np.max(np.abs(raw.trade_npvs.array-reference))),
                        "max_npv_difference":float(np.max(np.abs(risk.npvs-ql_portfolio))),
                        "max_loss_difference":float(np.max(np.abs(risk.losses-ql_losses))),
                        "max_base_trade_difference":float(np.max(np.abs(raw.base_trade_npvs.array-actual_base))),
                        "tail":{}}
                for t,q in zip(risk.tail_risk,exact_tail,strict=True):
                    report["tail"][str(t.confidence)]={"var":t.var,"es":t.expected_shortfall,
                        "var_abs_error":abs(t.var-q.var),"es_abs_error":abs(t.expected_shortfall-q.expected_shortfall)}
                    assert abs(t.var-q.var)<=6e-7 and abs(t.expected_shortfall-q.expected_shortfall)<=6e-7
                record["backends"][backend.identity.name]=report
            output["cases"][n]=record
            print(f"{n}: native QL {ql_seconds:.3f}s, scalar {scalar_seconds:.3f}s; "+
                  ", ".join(f"{name} {r['typed_risk_seconds']:.3f}s max PV error {r['max_npv_difference']:.2g}"
                            for name,r in record["backends"].items()),flush=True)
    result=json.dumps(output,indent=2)
    if args.output:
        args.output.write_text(result+"\n")
    print(result)


if __name__=="__main__":
    main()
