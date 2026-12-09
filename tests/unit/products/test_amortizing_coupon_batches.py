"""One native worker per compatible bond leg, with unchanged coupon economics."""
from dataclasses import replace
from datetime import date

import QuantLib as ql
import pytest

from ingot.cashflows import ql_evaluation
from ingot.cashflows.ore_swap import (
    PreparedSwapLegGeometry, SwapLegInput, evaluate_ore_swap_leg,
)
from ingot.products.bond import price_bond
from ingot.products.bond_cashflows import compile_bond_cashflows, value_bond_coupons
from ingot.products.bond_terms import BondCouponLeg, BondRateStep, BondExCouponTerms
from tests.unit.products.test_bond import (
    ASOF, ISSUE, END, FACE, contract, coupon_terms, market, qd, pd, ql_date, ql_flat,
)
from tests.unit.products.test_principal_bond import (
    _independent_schedule, _principal_from_native_dates, _assert_native,
)


def _record_workers(monkeypatch):
    calls = []
    real = ql_evaluation._isolated_worker

    def counted(mode, payload, label, expected):
        calls.append((mode, expected))
        return real(mode, payload, label, expected)

    monkeypatch.setattr(ql_evaluation, "_isolated_worker", counted)
    return calls


def _compare_to_individual_worker_calls(spec, inputs, calls, mode):
    compiled = compile_bond_cashflows(spec)
    discount = inputs.curves[0].resolve(inputs.asof)
    projection = inputs.curves[2].resolve(inputs.asof)
    index = spec.floating_indices[0]
    projections = {index: projection}
    kwargs = dict(asof=inputs.asof, global_fixings=inputs.fixings,
                  discount_curve=discount, projection_curves=projections,
                  today_fixing="historical",
                  use_at_par_coupons_curves=True, use_at_par_coupons_trades=True)
    calls.clear()
    actual = value_bond_coupons(spec, compiled, inputs, discount, projections,
                               "historical", False, True, True)
    assert calls == [(mode,len(actual))]
    calls.clear()
    # Reproduce the old unique-economics worker dispatch independently,
    # not a second invocation of the optimized batched entrypoint.
    expected = []
    for row in actual:
        plan = row.plan
        values = evaluate_ore_swap_leg(
            SwapLegInput(spec.trade_id, plan.leg_number, spec.currency, plan.terms),
            **kwargs, coupon_numbers=(plan.coupon.number,),
            prepared_geometry=compiled.geometries[plan.leg_number-1])
        expected.extend(values)
    assert calls == [(mode,1)] * len(actual)
    # Exact dataclass equality covers rates, raw fixings, origins, native
    # accruals, notional, payment/accrual dates, PVs and curve identities.
    assert tuple(row.value for row in actual) == tuple(expected)


def test_amortizing_stepped_ibor_ex_coupon_one_worker_and_native_price(monkeypatch):
    asof = date(2025,5,14)
    schedule = _independent_schedule(ISSUE,END)
    balances = (FACE,1_100_000.,900_000.,700_000.,500_000.,300_000.)
    spreads = (.004,.004,.006,.006,.008,.008)
    principal = _principal_from_native_dates(schedule,balances)
    terms = coupon_terms(fixed_rate=None,index_name="EUR-EURIBOR-6M",spread=spreads[0])
    steps = (BondRateStep(pd(schedule[2]),spreads[2]),BondRateStep(pd(schedule[4]),spreads[4]))
    spec = contract(coupon_terms=None,coupon_legs=(BondCouponLeg(terms,steps),),
                    principal_schedule=principal,ex_coupon_terms=BondExCouponTerms("5D","TARGET","F"))
    with ql_date(asof):
        index = ql.Euribor6M(ql_flat(asof,.046))
        fixing = index.fixingDate(qd(ISSUE))
        inputs = market(asof,fixings={("EUR-EURIBOR-6M",pd(fixing)):.031})
        calls = _record_workers(monkeypatch)
        actual = price_bond(spec,inputs,projection_curve_id="forecast")
        assert calls == [("--worker",6)]
        index.addFixing(fixing,.031)
        try:
            leg = ql.IborLeg(list(balances),schedule,index,ql.ActualActual(ql.ActualActual.ISDA),
                spreads=list(spreads),exCouponPeriod=ql.Period("5D"),
                exCouponCalendar=ql.TARGET(),exCouponConvention=ql.Following)
            oracle = ql.Bond(2,ql.TARGET(),qd(ISSUE),leg)
            ql.setCouponPricer(oracle.cashflows(),ql.BlackIborCouponPricer())
            oracle.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof,.021)))
            _assert_native(actual,oracle)
        finally:
            index.clearFixings()
    assert actual.cashflows[0].fixing_source=="global"
    assert actual.cashflows[0].fixing_value==.031
    assert actual.cashflows[0].excluded_ex_coupon_at_asof
    assert actual.cashflows[0].signed_npv==0.
    assert actual.accrued_per100<0.
    _compare_to_individual_worker_calls(spec,inputs,calls,"--worker")


def test_amortizing_overnight_coupons_share_one_worker_and_exact_native_rows(monkeypatch):
    start,end,asof = date(2025,1,2),date(2025,4,2),date(2024,12,2)
    schedule = _independent_schedule(start,end,"1M")
    balances = (FACE,900_000.,300_000.)
    terms = coupon_terms(start=start,end=end,tenor="1M",fixed_rate=None,
                        index_name="EUR-ESTER",coupon_day_count="ACT/360",spread=.002)
    spec = contract(issue_date=start,maturity_date=end,coupon_terms=None,
        coupon_legs=(BondCouponLeg(terms,(BondRateStep(pd(schedule[1]),.003),)),),
        principal_schedule=_principal_from_native_dates(schedule,balances))
    inputs = market(asof)
    calls = _record_workers(monkeypatch)
    actual = price_bond(spec,inputs,projection_curve_id="forecast")
    assert calls == [("--overnight-worker",3)]
    assert actual.signed_npv>0.
    _compare_to_individual_worker_calls(spec,inputs,calls,"--overnight-worker")


def test_per_coupon_economics_are_geometry_bound_and_do_not_redefine_notional_flows():
    terms = coupon_terms()
    geometry = PreparedSwapLegGeometry(terms)
    reference = market().curves[0].resolve(ASOF)
    kwargs = dict(asof=ASOF,global_fixings={},discount_curve=reference,
                  projection_curves={},today_fixing="projected",
                  use_at_par_coupons_curves=True,use_at_par_coupons_trades=True,
                  coupon_numbers=(1,2),prepared_geometry=geometry)
    leg = SwapLegInput("fixed",1,"EUR",terms)
    changes = {1:replace(terms,notional=234_567.,fixed_rate=.04),
               2:replace(terms,notional=123_456.,fixed_rate=-.005)}
    batched = evaluate_ore_swap_leg(leg,**kwargs,coupon_terms_by_number=changes)
    per_coupon = tuple(evaluate_ore_swap_leg(SwapLegInput("fixed",1,"EUR",value),
        **(kwargs|{"coupon_numbers":(number,)}))[0] for number,value in changes.items())
    assert batched==per_coupon
    with pytest.raises(ValueError,match="exactly the selected"):
        evaluate_ore_swap_leg(leg,**kwargs,coupon_terms_by_number={1:terms})
    with pytest.raises(ValueError,match="exactly the selected"):
        evaluate_ore_swap_leg(leg,**kwargs,coupon_terms_by_number={True:terms,2:terms})
    with pytest.raises(ValueError,match="does not match"):
        evaluate_ore_swap_leg(leg,**kwargs,
            coupon_terms_by_number={1:terms,2:replace(terms,payment_lag=1)})
    exchanges = replace(terms,notional_final_exchange=True)
    with pytest.raises(ValueError,match="principal exchanges"):
        evaluate_ore_swap_leg(SwapLegInput("fixed",1,"EUR",exchanges),
            **(kwargs|{"prepared_geometry":PreparedSwapLegGeometry(exchanges)}),
            coupon_terms_by_number={1:exchanges,2:exchanges})
