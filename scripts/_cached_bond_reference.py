"""Independent QL instrument caching for the bounded research bond cases.

This is a benchmark fixture, not an INGOT pricing adapter. Native public
product calls are the independent per-row reference. A cached model variant
is allowed into the timing ladder only after actual numerical parity.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from hashlib import sha256
from math import exp
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.daycounts import day_counter
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.products.callable_bond import BondExercise, HullWhiteCallableModel, price_callable_bond
from ingot.products.convertible_bond import price_convertible_bond
from tests.unit.products.test_callable_bond import (
    ASOF as CALL_ASOF, EVENT, contract as fixed_bond, coupon_terms, callable_contract,
    market as callable_market,
)
from tests.unit.products.test_convertible_bond import _case as convertible_source, _curve

qd = ql.Date.from_date


@contextmanager
def native_settings(asof):
    settings = ql.Settings.instance()
    previous = (settings.evaluationDate, settings.includeReferenceDateEvents,
                settings.includeTodaysCashFlows)
    try:
        settings.evaluationDate = qd(asof)
        settings.includeReferenceDateEvents = False
        settings.includeTodaysCashFlows = False
        yield
    finally:
        settings.evaluationDate, settings.includeReferenceDateEvents, settings.includeTodaysCashFlows = previous


def make_schedule(terms):
    # Only the exact fixture subset is supported here. No silent conventions
    # or event/coupon transformations are attempted by this benchmark.
    calendar = resolve_calendar(terms.calendar)
    assert terms.convention in {"F","Following"} and terms.term_convention in {"F","Following"}
    assert terms.rule == "Forward" and not terms.end_of_month and terms.payment_lag == 0
    return ql.Schedule(qd(terms.start),qd(terms.end),ql.Period(terms.tenor),calendar,
        ql.Following,ql.Following,ql.DateGeneration.Forward,False,
        qd(terms.first_date) if terms.first_date else ql.Date(),
        qd(terms.next_to_last_date) if terms.next_to_last_date else ql.Date())


@dataclass(frozen=True)
class CallableCase:
    name: str
    contracts: tuple
    model: HullWhiteCallableModel
    asof: date
    days: tuple
    base_rates: tuple
    axes: tuple[str,...]
    stress: tuple[float,...]

    @property
    def currency(self):
        return self.contracts[0].bond.currency

    @property
    def identity(self):
        return sha256(repr(self).encode()).hexdigest()

    def discounts(self,z):
        shifted = np.asarray(self.base_rates) + .005*np.asarray(z)
        return (1.,*(exp(-rate*(day-self.asof).days/365.) for rate,day in
                     zip(shifted,self.days[1:],strict=True)))

    def market(self,z):
        reference = DatedCurve("reference",self.currency,tuple(zip(self.days,self.discounts(z))),
                               day_count="A365F")
        # The historical single-bond input also contained an unused 'income'
        # curve. Both economic NPV roles in these fixtures select reference.
        income = DatedCurve("income",self.currency,tuple(zip(self.days,
            (1.,*(df*exp(-.01*(day-self.asof).days/365.) for df,day in
                  zip(self.discounts(z)[1:],self.days[1:],strict=True))))),
            day_count="A365F")
        return MarketInputs(self.asof,(reference,income),{},"synthetic callable exact benchmark")

    def public_price(self,z):
        inputs = self.market(z)
        return tuple(price_callable_bond(spec,inputs,self.model).signed_npv for spec in self.contracts)


class CachedCallable:
    """Reuse schedule/instrument, compare relinked HW model vs rebuild model."""

    def __init__(self,case:CallableCase,mode:str):
        if mode not in {"relink_model", "rebuild_model"}:
            raise ValueError("unknown callable cache mode")
        self.case,self.mode=case,mode
        self.dates=tuple(qd(day) for day in case.days)
        self.handle=ql.RelinkableYieldTermStructureHandle()
        self.instruments=[]
        for spec in case.contracts:
            b=spec.bond
            rights=ql.CallabilitySchedule()
            for event in spec.exercises:
                # Native clean/dirty call/put quote only; no fee or delayed
                # exercise settlement in this direct source test.
                assert event.include_accrual and event.fee_per100==0
                quote=ql.BondPrice(event.price_per100,
                    ql.BondPrice.Clean if event.price_type=="Clean" else ql.BondPrice.Dirty)
                rights.append(ql.Callability(quote,
                    ql.Callability.Call if event.exercise_type=="Call" else ql.Callability.Put,
                    qd(event.exercise_date)))
            schedule=make_schedule(b.coupon_terms)
            instrument=ql.CallableFixedRateBond(b.settlement_days,b.face_amount,schedule,
                [b.coupon_terms.fixed_rate],day_counter(b.coupon_terms.coupon_day_count),ql.Following,
                b.redemption_per100,qd(b.issue_date),rights)
            # Source fixture has no live payments through settlement; the
            # ordinary pre-settlement NPV component is exactly absent.
            assert all(c.date()<=qd(case.asof) or c.date()>instrument.settlementDate()
                       for c in instrument.cashflows())
            self.instruments.append(instrument)
        self._update(np.zeros(len(case.axes)))
        if mode=="relink_model":
            self._bind_model()

    def _bind_model(self):
        m=self.case.model
        # Shared market model is safe in this sequential experiment; engines
        # have their own instrument/grid arguments. A new lattice is still
        # built at every actual price call (no cached future-payoff marks).
        self.model=ql.HullWhite(self.handle,m.mean_reversion,m.volatility)
        self.engines=tuple(ql.TreeCallableFixedRateBondEngine(self.model,m.time_steps)
                           for _ in self.instruments)
        for instrument,engine in zip(self.instruments,self.engines,strict=True):
            instrument.setPricingEngine(engine)

    def _update(self,z):
        self.handle.linkTo(ql.DiscountCurve(self.dates,self.case.discounts(z),ql.Actual365Fixed()))
        if self.mode=="rebuild_model":
            self._bind_model()

    def price_timed(self,z):
        started=perf_counter()
        self._update(z)
        transferred=perf_counter()
        values=[]
        for spec,instrument in zip(self.case.contracts,self.instruments,strict=True):
            instrument.recalculate()
            values.append(spec.bond.holdings*instrument.NPV())
        return tuple(values),transferred-started,perf_counter()-transferred

    def price(self,z):
        return self.price_timed(z)[0]


def callable_case(complex_case=False,steps=None):
    if not complex_case:
        days=(CALL_ASOF,CALL_ASOF+timedelta(days=365*15))
        return CallableCase("callable_eur_single", (callable_contract(BondExercise(EVENT,"Call",100)),),
            HullWhiteCallableModel(.03,.01,steps or 96),CALL_ASOF,days,(.021,),
            ("reference 15Y built continuous zero rate ±50bp per standard unit",),(7.,))
    # Three distinctly exercised instruments on one nonflat selected curve.
    # Source maturity/coupon/event budgets all native supported; no exercise
    # replication via an ad-hoc payoff model.
    configurations=(
        (date(2027,11,18),.028,1.0,(
            BondExercise(date(2026,2,18),"Put",99.3,"Clean"),
            BondExercise(date(2026,8,18),"Call",100.4,"Dirty"))),
        (date(2029,11,18),.042,.85,(
            BondExercise(date(2026,11,18),"Call",101.0,"Clean"),
            BondExercise(date(2027,6,18),"Call",100.0,"Clean"),
            BondExercise(date(2028,6,19),"Call",99.7,"Dirty"))),
        (date(2030,11,18),.021,-.4,(
            BondExercise(date(2027,2,18),"Put",100.0,"Clean"),
            BondExercise(date(2028,11,20),"Call",101.2,"Clean"),
            BondExercise(date(2029,5,18),"Call",100.0,"Dirty"))),
    )
    specs=[]
    for i,(end,coupon,holding,events) in enumerate(configurations):
        bond=fixed_bond(trade_id=f"call-{i}",security_id=f"iss-{i}",maturity_date=end,
                        holdings=holding,coupon_terms=coupon_terms(end=end,fixed_rate=coupon))
        specs.append(callable_contract(*events,bond=bond))
    days=(CALL_ASOF,*(CALL_ASOF+timedelta(days=365*y) for y in (1,3,5,10)))
    return CallableCase("callable_eur_three_trades_keyrates",tuple(specs),
        HullWhiteCallableModel(.03,.01,steps or 256),CALL_ASOF,days,(.021,.023,.027,.03),
        tuple(f"reference {y}Y built continuous zero rate ±50bp per standard unit" for y in (1,3,5,10)),
        (-5.,6.,-4.,5.))


@dataclass(frozen=True)
class ConvertibleCase:
    name: str
    contracts: tuple
    markets: tuple
    steps: int
    axes: tuple[str,...]
    stress: tuple[float,...]

    @property
    def asof(self):
        return self.markets[0].asof

    @property
    def currency(self):
        return self.contracts[0].bond.currency

    @property
    def identity(self):
        return sha256(repr(self).encode()).hexdigest()

    def levels(self,z,i):
        m=self.markets[i]
        return (.03+.005*z[0],m.spot.value*(1+.08*z[1]),
                m.volatility.volatility*(1+.15*z[2]),
                m.issuer_spread.spread*(1+.2*z[3+i]))

    def public_price(self,z):
        values=[]
        for i,(contract,market) in enumerate(zip(self.contracts,self.markets,strict=True)):
            rate,spot,vol,spread=self.levels(z,i)
            curve=_curve(market.asof,contract.bond.currency,market.discount_curve.curve_id,
                         rate,clock=market.discount_curve.day_count)
            moved=replace(market,discount_curve=curve,equity_risk_free_curve=curve,
                spot=replace(market.spot,value=spot),volatility=replace(market.volatility,volatility=vol),
                issuer_spread=replace(market.issuer_spread,spread=spread))
            values.append(price_convertible_bond(contract,moved,time_steps=self.steps).signed_npv)
        return tuple(values)


class CachedConvertible:
    """Reuse QL source instrument/process/engine, update observable quotes."""

    def __init__(self,case:ConvertibleCase):
        self.case=case
        self.rows=[]
        for contract,market in zip(case.contracts,case.markets,strict=True):
            b=contract.bond
            dc=day_counter(market.discount_curve.day_count)
            resolved=market.resolve(security_id=b.security_id,underlying_id=contract.underlying_id,
                currency=b.currency,reference_curve_id=b.reference_curve_id,exercise_date=contract.exercise_date)
            assert abs(resolved.risk_free_rate-.03)<1e-12
            rate,spot,vol,credit=(ql.SimpleQuote(value) for value in
                (.03,market.spot.value,market.volatility.volatility,market.issuer_spread.spread))
            risk_free=ql.YieldTermStructureHandle(ql.FlatForward(qd(case.asof),ql.QuoteHandle(rate),dc))
            dividend=ql.YieldTermStructureHandle(ql.FlatForward(qd(case.asof),resolved.dividend_yield,dc))
            black=ql.BlackVolTermStructureHandle(ql.BlackConstantVol(qd(case.asof),ql.NullCalendar(),
                ql.QuoteHandle(vol),dc))
            process=ql.BlackScholesMertonProcess(ql.QuoteHandle(spot),dividend,risk_free,black)
            instrument=ql.ConvertibleFixedCouponBond(ql.EuropeanExercise(qd(contract.exercise_date)),
                100*contract.conversion_ratio/b.face_amount,ql.CallabilitySchedule(),qd(b.issue_date),
                b.settlement_days,[b.coupon_terms.fixed_rate],day_counter(b.coupon_terms.coupon_day_count),
                make_schedule(b.coupon_terms),b.redemption_per100)
            assert instrument.settlementDate()==qd(case.asof)
            engine=ql.BinomialCRRConvertibleEngine(process,case.steps,ql.QuoteHandle(credit))
            instrument.setPricingEngine(engine)
            self.rows.append((instrument,engine,process,(rate,spot,vol,credit),
                              b.face_amount*b.holdings/100.))

    def price_timed(self,z):
        started=perf_counter()
        for i,(_,_,_,quotes,_) in enumerate(self.rows):
            for quote,level in zip(quotes,self.case.levels(z,i),strict=True):
                quote.setValue(float(level))
        transferred=perf_counter()
        values=[]
        for instrument,_,_,_,scale in self.rows:
            instrument.recalculate()
            values.append(scale*instrument.NPV())
        return tuple(values),transferred-started,perf_counter()-transferred

    def price(self,z):
        return self.price_timed(z)[0]


def convertible_case(complex_case=False,steps=None):
    if not complex_case:
        contract,market=convertible_source(face=100_000.,holdings=10.)
        return ConvertibleCase("convertible_gbp_single",(contract,),(market,),steps or 128,
            ("shared flat zero rate ±50bp","spot ±8% relative","flat vol ±15% relative","issuer spread ±20% relative"),
            (6.,-4.5,3.5,4.))
    specs,markets=[],[]
    terms=(
        (date(2027,4,9),1.8,.012,.21,10.),
        (date(2027,10,9),2.1,.018,.26,7.),
        (date(2027,12,9),2.45,.027,.19,-3.),
    )
    for i,(expiry,ratio,spread,vol,holding) in enumerate(terms):
        contract,market=convertible_source(face=100_000.,holdings=holding,maturity=expiry,
                                           ratio_per100=ratio,credit_spread=spread)
        bond=replace(contract.bond,trade_id=f"convertible-{i}",security_id=f"issuer-{i}")
        contract=replace(contract,bond=bond)
        market=replace(market,issuer_spread=replace(market.issuer_spread,quote_id=f"spread-{i}",
            security_id=bond.security_id),volatility=replace(market.volatility,volatility=vol,quote_id=f"vol-{i}"))
        specs.append(contract)
        markets.append(market)
    return ConvertibleCase("convertible_gbp_three_trades",tuple(specs),tuple(markets),steps or 256,
        ("shared flat zero rate ±50bp","shared spot ±8% relative",
         "coherent relative shock to three explicit expiry vols ±15%",
         *(f"issuer-{i} spread ±20% relative" for i in range(3))),
        (6.,-4.5,3.5,4.,-2.,3.))
