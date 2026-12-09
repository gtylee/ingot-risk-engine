"""Independent QL / hand bond-forward replay on the shared financing curve roles."""
from dataclasses import replace
from datetime import date, timedelta
from math import fsum

import numpy as np
import pytest
import QuantLib as ql

from ingot import (
    AnalyticsRequest, MarketConfiguration, MarketInputs, ModelConfiguration,
    NativeScenarioConfiguration, Portfolio, ValuationContext,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.native_scenarios import build_native_lgm_market
from ingot.products.bond_forward import price_bond_forward
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.scenario_pricing.lgm_bond_forward_paths import (
    compile_lgm_bond_forward_path_plan, price_lgm_bond_forward_path_marks, ForwardRealisedPayoff,
)
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams
from ingot.scenario_pricing.lgm_yield_roles import yield_role_fingerprint_key
from tests.unit.scenario_pricing.test_lgm_bond_paths import (
    ASOF, FACE, INDEX, MATURITY, QDATE, DISCOUNT, USD_DISCOUNT, INCOME, PROJECTION,
    _amortising, _contract, _terms, _schedule, _payment, _dated_curve,
    _initial_ql_curve, _conditional_ql_curve,
)

PAYOFF = "sterling-payoff"
USD_INCOME = "dollar-income"
USD_REFERENCE = "dollar-reference"
USD_PAYOFF = "dollar-payoff"
COMPENSATION = date(2024, 5, 14)
F = date(2024, 7, 4)
S = F + timedelta(days=12)
DISCOUNT_IDS = {"GBP": DISCOUNT, "USD": USD_DISCOUNT}


def _forward(trade_id, bond=None, **changes):
    bond = bond or replace(_contract("underlying-" + trade_id, terms=_terms(), holdings=1.75),
                           income_curve_id=DISCOUNT)
    return BondForwardContract(**(dict(
        trade_id=trade_id, bond=bond, forward_maturity=F,
        settlement_type="Cash", cash_settlement_date=F,
        strike=99.5, strike_unit="per100", price_basis="dirty",
        long_in_forward=True, discount_curve_id=bond.reference_curve_id,
    ) | changes))


def _compile(contract, **kwargs):
    return compile_lgm_bond_forward_path_plan(
        contract, asof=ASOF, model_discount_curve_id=DISCOUNT_IDS[contract.currency], **kwargs)


def _cases():
    distinct = replace(_contract("underlying-distinct", terms=_terms(), holdings=2.3),
                       reference_curve_id=INCOME, income_curve_id=PROJECTION)
    carrying = replace(_contract("underlying-physical", terms=_terms(rate=-.012), holdings=1.4),
                       settlement_days=0, income_curve_id=DISCOUNT)
    foreign = replace(_contract("underlying-foreign", currency="USD", holdings=1.35),
                      reference_curve_id=USD_REFERENCE, income_curve_id=USD_INCOME)
    amortising = replace(_amortising("underlying-partial", holdings=1.75),
                         income_curve_id=PROJECTION)
    return (
        _forward("same-dirty", compensation_amount=1243., compensation_date=COMPENSATION),
        _forward("clean-distinct", distinct, forward_maturity=date(2024, 7, 2),
                 cash_settlement_date=date(2024, 7, 2), price_basis="clean",
                 discount_curve_id=PAYOFF, compensation_amount=1575., compensation_date=COMPENSATION),
        _forward("foreign-zero-short", foreign, strike=190_000., strike_unit="amount",
                 long_in_forward=False, discount_curve_id=USD_PAYOFF),
        _forward("physical-same-day", carrying, settlement_type="Physical", cash_settlement_date=None,
                 forward_maturity=date(2024, 6, 28), price_basis="clean"),
        _forward("delayed", distinct, cash_settlement_date=S, discount_curve_id=PAYOFF,
                 long_in_forward=False, compensation_amount=1953., compensation_date=COMPENSATION),
        _forward("amortising", amortising, price_basis="clean", discount_curve_id=PAYOFF),
    )


def _market(plans, *, path_count=4, omit_role=None):
    curves = (
        _dated_curve(DISCOUNT, "GBP", -.011, "ACT/360"),
        _dated_curve(INCOME, "GBP", .018, "ACT/365F"),
        _dated_curve(PROJECTION, "GBP", -.029, "ACT/365F"),
        _dated_curve(PAYOFF, "GBP", .037, "ACT/360"),
        _dated_curve(USD_DISCOUNT, "USD", .031, "ACT/365F"),
        _dated_curve(USD_REFERENCE, "USD", .052, "ACT/360"),
        _dated_curve(USD_INCOME, "USD", .043, "ACT/365F"),
        _dated_curve(USD_PAYOFF, "USD", -.004, "ACT/365F"),
    )
    dated = MarketInputs(ASOF, curves, {}, "independent financing curve roles")
    model = ModelConfiguration(
        rate_parameters={
            code: LGMParams.constant(alpha, kappa, model_reference_date=ASOF, model_day_counter=clock)
            for code, alpha, kappa, clock in (
                ("GBP", .014, .03, "ACT/360"), ("USD", .018, .045, "ACT/365F"))
        },
        model_discount_curves=DISCOUNT_IDS, currencies=("GBP", "USD"),
        fx_factors=(FxLgmFactor("USD", "GBP", (), (.12,)),),
        correlation=((1., .2, .15), (.2, 1., -.1), (.15, -.1, 1.)),
        measure_currency="GBP", process_clock="ACT/ACT",
    )
    observations = {ASOF, date(2024, 4, 2)}
    for plan in plans:
        observations.update(day+timedelta(days=k) for day in plan.event_dates for k in (-1, 0, 1))
    request = AnalyticsRequest(
        ValuationContext(ASOF, "GBP"), Portfolio((_contract("placeholder"),)),
        dated, MarketConfiguration("financing-market", DISCOUNT_IDS, {}),
        model=model, scenario=NativeScenarioConfiguration(tuple(sorted(observations)), path_count, 42),
    )
    required_roles = {key: ccy for plan in plans for key, ccy in plan.required_curve_ids.items()
                      if key != omit_role}
    market, _ = build_native_lgm_market(request, (), {c.curve_id:c.resolve(ASOF) for c in curves},
        initial_fx_spots={"USDGBP": .79},
        additional_payment_dates=tuple(day for plan in plans for day in plan.event_dates),
        additional_curve_query_dates=tuple(day for plan in plans for day in plan.query_dates),
        additional_yield_curves=required_roles)
    return dated, market


def _oracle(contract, dated, market, *, amortising=False):
    """Actual QL payment geometry and independent conditional role discounts.

    Build the fixed coupons, explicit principal and accrued/face from known
    contract terms; do not consult INGOT's compiled plan or mark kernel.
    """
    bond = contract.bond
    calendar = ql.UnitedKingdom() if bond.currency == "GBP" else ql.UnitedStates(ql.UnitedStates.Settlement)
    maturity = QDATE(contract.forward_maturity)
    delivery = calendar.advance(maturity, bond.settlement_days, ql.Days)
    settlement = delivery if contract.settlement_type == "Physical" else QDATE(contract.cash_settlement_date)
    terms = bond.resolved_coupon_legs[0].terms if bond.resolved_coupon_legs else None
    coupon_rows = []
    if terms:
        schedule = _schedule(terms)
        for n, (start, end) in enumerate(zip(schedule, schedule[1:])):
            face = 100_000. if amortising and n >= 2 else FACE
            rate = -.012 if amortising and n >= 3 else terms.fixed_rate
            coupon_rows.append(ql.FixedRateCoupon(
                _payment(end, terms), face, rate, ql.Actual365Fixed(), start, end))
    if amortising:
        repayments = ((_payment(schedule[2],terms), 37_500., 101.),
                      (_payment(schedule[-1],terms),100_000.,103.))
    else:
        redemption = coupon_rows[-1].date() if coupon_rows else calendar.adjust(QDATE(MATURITY))
        repayments = ((redemption, FACE, bond.redemption_per100),)
    principal = tuple(ql.SimpleCashFlow(amount*quote/100., day) for day, amount, quote in repayments)
    entitled = tuple(flow for flow in (*coupon_rows, *principal) if flow.date() > maturity)
    accrued_coupon = next((flow for flow in coupon_rows if flow.date() > delivery), None)
    accrued = bond.holdings * (accrued_coupon.accruedAmount(delivery) if accrued_coupon else 0.)
    effective_face = bond.holdings*(FACE-fsum(amount for day, amount, _ in repayments if day <= delivery))
    strike = (effective_face*contract.strike/100. if contract.strike_unit == "per100" else contract.strike)
    dirty_strike = strike + (accrued if contract.price_basis == "clean" else 0.)
    direction = 1. if contract.long_in_forward else -1.
    initial = {c.curve_id:_initial_ql_curve(c) for c in dated.curves}
    dates = market.paths.grid.calendar_dates
    results = np.zeros((len(dates),len(market.paths.path_ids)))
    realised = np.zeros(len(market.paths.path_ids))
    for path in range(len(market.paths.path_ids)):
        for row, day in enumerate(dates):
            qday = QDATE(day)
            if qday <= maturity:
                reference = _conditional_ql_curve(initial[bond.reference_curve_id], market,
                    bond.currency,row,path,[f.date().to_date() for f in entitled])
                income = _conditional_ql_curve(initial[bond.income_curve_id], market,
                    bond.currency,row,path,[maturity.to_date()])
                fwd = bond.holdings * fsum(f.amount()*reference.discount(f.date()) for f in entitled) / income.discount(maturity)
                amount = direction*(fwd-dirty_strike)
                if qday == maturity:
                    realised[path] = amount
            elif qday < settlement:
                amount = realised[path]
            else:
                continue
            if qday >= settlement:
                continue
            payoff = _conditional_ql_curve(initial[contract.discount_curve_id], market,
                bond.currency,row,path,[settlement.to_date(),
                    *([contract.compensation_date] if contract.compensation_date else [])])
            local = amount*payoff.discount(settlement)
            if contract.compensation_amount and day < contract.compensation_date:
                local -= direction*contract.compensation_amount*payoff.discount(QDATE(contract.compensation_date))
            results[row,path] = local*(market.paths.fx_spots["USDGBP"][row,path] if bond.currency=="USD" else 1.)
    return results, realised, accrued, effective_face


def test_fixed_and_zero_forward_paths_match_independent_ql_all_roles():
    contracts = _cases()
    plans = tuple(_compile(c, allow_frozen_cash_receivable=c.trade_id=="delayed") for c in contracts)
    dated, market = _market(plans)
    got = price_lgm_bond_forward_path_marks(plans,market)
    assert got.identity == market.paths.identity
    assert got.dates == market.paths.grid.calendar_dates
    assert all(set(p.event_dates) <= set(got.dates) for p in plans)
    assert max(day for p in plans for day in p.query_dates) > got.dates[-1]
    assert max(day for p in plans for day in p.query_dates) not in got.dates
    for contract,plan in zip(contracts,plans,strict=True):
        expected,realised,accrued,effective_face = _oracle(contract,dated,market,
                                                         amortising=contract.trade_id=="amortising")
        matrix = got.marks[contract.trade_id]
        np.testing.assert_allclose(matrix,expected,atol=3e-8,rtol=0.)
        deterministic = price_bond_forward(contract,dated)
        conversion = .79 if contract.currency=="USD" else 1.
        np.testing.assert_allclose(matrix[0],deterministic.signed_npv*conversion,rtol=0.,atol=3e-8)
        assert plan.accrued_amount_at_delivery == pytest.approx(accrued,abs=1e-10)
        assert plan.effective_face_at_delivery == effective_face
        receipt = got.payoff_receipts[contract.trade_id]
        np.testing.assert_allclose(receipt.signed_local_amount,realised,atol=3e-8,rtol=0.)
        assert receipt.identity == got.identity
        assert receipt.fixing_date == plan.forward_maturity
        assert receipt.payment_date == plan.payoff_date
        assert receipt.compensation_date == plan.compensation_date
        assert receipt.compensation_amount == plan.compensation_amount
        assert receipt.plan_fingerprint == plan.plan_fingerprint
        assert receipt.payoff_discount_curve_id == plan.discount_curve_id
        assert receipt.payoff_discount_curve_fingerprint == market.paths.curve_fingerprints[
            yield_role_fingerprint_key(plan.discount_curve_id, plan.currency)]
        assert got.payoff_receipt_digests[contract.trade_id] == receipt.receipt_digest
        assert receipt.frozen_discount_dates == tuple(
            day for day in got.dates if plan.forward_maturity <= day < plan.payoff_date)
        assert receipt.frozen_discount_factors.shape == (
            len(receipt.frozen_discount_dates), len(got.identity.path_ids))
        assert np.ptp(receipt.signed_local_amount) > 100.
        assert np.all(matrix[got.dates.index(plan.payoff_date):]==0.)
        with pytest.raises(ValueError):
            receipt.signed_local_amount.setflags(write=True)
        # Changing view metadata must not alter the receipt's next access.
        changed = receipt.signed_local_amount
        changed.shape = (len(receipt.identity.path_ids),1)
        assert receipt.signed_local_amount.shape == (len(receipt.identity.path_ids),)
    # F is a payment date. Entitlement excludes both coupon and principal on
    # F but retains a coupon between F and the rolling delivery date.
    same, clean, _, physical, delayed, amortising = plans
    assert all(row.payment_date>F for row in same.entitled_payments)
    assert any(row.payment_date==F for row in clean.entitled_payments)
    assert clean.delivery_date==F
    assert amortising.effective_face_at_delivery == 100_000.*amortising.holdings
    assert all(row.payment_date>F for row in amortising.entitled_payments)
    assert physical.delivery_date==physical.forward_maturity
    assert not got.payoff_receipts["physical-same-day"].frozen_cash_receivable
    assert got.payoff_receipts["delayed"].frozen_cash_receivable
    assert np.any(got.marks["delayed"][got.dates.index(F)]!=0.)
    assert np.any(got.marks["delayed"][got.dates.index(S-timedelta(days=1))]!=0.)


def test_bond_forward_path_scope_and_role_validation_fail_closed():
    base = _forward("plain")
    with pytest.raises(UnsupportedAnalyticsError,match="fixed or zero"):
        _compile(_forward("frn",replace(base.bond,coupon_terms=_terms(index=INDEX))))
    with pytest.raises(UnsupportedAnalyticsError,match="spread"):
        _compile(base,security_spread=.001)
    with pytest.raises(UnsupportedAnalyticsError,match="delayed physical"):
        _compile(replace(base,settlement_type="Physical",cash_settlement_date=None),
                 allow_frozen_cash_receivable=True)
    with pytest.raises(UnsupportedAnalyticsError,match="frozen receivable"):
        _compile(replace(base,cash_settlement_date=S))
    with pytest.raises(UnsupportedAnalyticsError,match="pre-F"):
        compile_lgm_bond_forward_path_plan(base,asof=F,model_discount_curve_id=DISCOUNT)
    with pytest.raises(ValueError,match="explicit boolean"):
        _compile(base,allow_frozen_cash_receivable="yes")
    distinct = _cases()[1]
    plan = _compile(distinct)
    _,market = _market((plan,),omit_role=PAYOFF)
    with pytest.raises(ValueError,match="yield role"):
        price_lgm_bond_forward_path_marks((plan,),market)
    _,market = _market((plan,))
    with pytest.raises(ValueError,match="model discount"):
        price_lgm_bond_forward_path_marks((replace(plan,model_discount_curve_id=PAYOFF),),market)
    with pytest.raises(ValueError,match="unique"):
        price_lgm_bond_forward_path_marks((plan,plan),market)


def _copy_receipt(receipt, **changes):
    """Reconstruct a changed receipt while preserving every unchanged source field."""
    fields = {name: getattr(receipt, name) for name in (
        "trade_id", "currency", "fixing_date", "payment_date", "identity",
        "signed_local_amount", "settlement_type", "frozen_cash_receivable",
        "payoff_discount_curve_id", "payoff_discount_curve_fingerprint",
        "frozen_discount_dates", "frozen_discount_factors", "plan_fingerprint",
        "compensation_date", "compensation_amount")}
    return ForwardRealisedPayoff(**(fields | changes))


def test_frozen_receipt_binds_foreign_fx_discount_and_same_day_payoff_digest():
    same = _cases()[0]
    foreign = replace(_cases()[2], trade_id="delayed-foreign", cash_settlement_date=S)
    plans = (_compile(same), _compile(foreign, allow_frozen_cash_receivable=True))
    dated, market = _market(plans)
    got = price_lgm_bond_forward_path_marks(plans, market)
    receipt = got.payoff_receipts[foreign.trade_id]
    expected_days = tuple(day for day in got.dates if F <= day < S)
    assert receipt.frozen_discount_dates == expected_days
    rows = tuple(got.dates.index(day) for day in expected_days)
    initial_payoff = _initial_ql_curve(next(
        curve for curve in dated.curves if curve.curve_id == foreign.discount_curve_id))
    independent = np.array([
        [_conditional_ql_curve(initial_payoff, market, foreign.currency, row, path, [S])
         .discount(QDATE(S)) for path in range(len(got.identity.path_ids))]
        for row in rows])
    np.testing.assert_allclose(receipt.frozen_discount_factors, independent, rtol=0., atol=2e-15)
    replay = receipt.signed_local_amount[None, :] * receipt.frozen_discount_factors
    replay *= market.paths.fx_spots["USDGBP"][list(rows)]
    np.testing.assert_array_equal(got.marks[foreign.trade_id][list(rows)], replay)
    with pytest.raises(ValueError):
        receipt.frozen_discount_factors.setflags(write=True)
    view = receipt.frozen_discount_factors
    view.shape = (view.size,)
    assert receipt.frozen_discount_factors.shape == independent.shape
    # The actual emitted digest guards even a same-day payoff whose mark
    # is zero and thus cannot identify the amount from the exposure cube.
    same_receipt = got.payoff_receipts[same.trade_id]
    assert not same_receipt.frozen_discount_dates
    changed_same = _copy_receipt(same_receipt,
                                 signed_local_amount=same_receipt.signed_local_amount+1.)
    assert changed_same.receipt_digest != same_receipt.receipt_digest
    with pytest.raises(ValueError, match="emitted digest"):
        replace(got, payoff_receipts={**got.payoff_receipts, same.trade_id:changed_same})
    changed_discount = _copy_receipt(receipt,
        frozen_discount_factors=receipt.frozen_discount_factors*1.001)
    with pytest.raises(ValueError, match="emitted digest"):
        replace(got, payoff_receipts={**got.payoff_receipts, foreign.trade_id:changed_discount})
    with pytest.raises(ValueError, match="positive"):
        _copy_receipt(receipt, frozen_discount_factors=np.zeros_like(receipt.frozen_discount_factors))
