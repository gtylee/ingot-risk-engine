"""Independent QuantLib and analytic checks of deterministic cash bonds."""
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, timedelta
from math import exp, fsum

import QuantLib as ql
import pytest

from ingot.cashflows.schedules import ScheduleTerms
from ingot.credit.curves import HazardRateNodes, SurvivalProbabilityNodes
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.products.bond import BondContract, BondCreditTerms, price_bond


ASOF = date(2025, 4, 9)
FACE = 1_250_000.0
ISSUE = date(2024, 11, 18)
END = date(2027, 11, 18)


def qd(day):
    return ql.Date(day.day, day.month, day.year)


def pd(day):
    return date(day.year(), day.month(), day.dayOfMonth())


@contextmanager
def ql_date(asof):
    settings = ql.Settings.instance()
    original, include = settings.evaluationDate, settings.includeReferenceDateEvents
    mode = ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = qd(asof)
        settings.includeReferenceDateEvents = False
        ql.IborCoupon.createAtParCoupons()
        yield
    finally:
        settings.evaluationDate = original
        settings.includeReferenceDateEvents = include
        (ql.IborCoupon.createAtParCoupons if mode else ql.IborCoupon.createIndexedCoupons)()


def flat(asof, curve_id, currency, rate):
    end = asof + timedelta(days=365 * 15)
    return DatedCurve(curve_id, currency, ((asof, 1.0), (end, exp(-rate * 15))))


def market(asof=ASOF, currency="EUR", rate=.021, *, fixings=None):
    return MarketInputs(asof, (
        flat(asof, "reference", currency, rate),
        flat(asof, "income", currency, rate + .01),
        flat(asof, "forecast", currency, rate + .025)),
        fixings or {}, "synthetic independent reference inputs")


def coupon_terms(**changes):
    return ScheduleTerms(**(dict(start=ISSUE, end=END, tenor="6M", calendar="TARGET",
        convention="F", term_convention="F", rule="Forward", end_of_month=False,
        payment_lag=0, payment_calendar="TARGET", payment_convention="F",
        coupon_day_count="ACT/ACT", notional=FACE, payer=False, fixed_rate=.03) | changes))


def contract(**changes):
    return BondContract(**(dict(trade_id="position", security_id="security", currency="EUR",
        issue_date=ISSUE, maturity_date=END, settlement_days=2, settlement_calendar="TARGET",
        face_amount=FACE, holdings=1.0, reference_curve_id="reference",
        coupon_terms=coupon_terms()) | changes))


def ql_flat(asof, rate):
    return ql.YieldTermStructureHandle(ql.FlatForward(qd(asof), rate, ql.Actual365Fixed()))


def test_fixed_bond_stub_negative_yield_matches_independent_quantlib():
    first_stub = date(2025, 2, 18)
    terms = coupon_terms(first_date=first_stub)
    spec = contract(coupon_terms=terms, holdings=-3.5, redemption_per100=103.25)
    result = price_bond(spec, market(rate=-.0125))
    with ql_date(ASOF):
        schedule = ql.Schedule(qd(ISSUE), qd(END), ql.Period("6M"), ql.TARGET(),
            ql.Following, ql.Following, ql.DateGeneration.Forward, False, qd(first_stub))
        independent = ql.FixedRateBond(2, FACE, schedule, [.03], ql.ActualActual(ql.ActualActual.ISDA),
            ql.Following, 103.25, qd(ISSUE), ql.TARGET())
        independent.setPricingEngine(ql.DiscountingBondEngine(ql_flat(ASOF, -.0125)))
        assert result.signed_npv == pytest.approx(-3.5 * independent.NPV(), abs=1e-8)
        assert result.signed_settlement_value == pytest.approx(-3.5 * independent.settlementValue(), abs=1e-8)
        assert result.dirty_price_per100 == pytest.approx(independent.dirtyPrice(), abs=1e-12)
        assert result.clean_price_per100 == pytest.approx(independent.cleanPrice(), abs=1e-12)
        assert result.accrued_per100 == pytest.approx(independent.accruedAmount(), abs=1e-12)
        assert result.maturity_date == pd(independent.cashflows()[-1].date())
    assert result.dirty_price_per100 > 100
    assert result.signed_accrued_amount < 0
    assert result.cashflows[-1].signed_amount == -3.5 * FACE * 1.0325
    assert fsum(flow.signed_npv for flow in result.cashflows) == pytest.approx(result.signed_npv)
    zero = price_bond(replace(spec, holdings=0), market(rate=-.0125))
    assert zero.signed_npv == zero.signed_settlement_value == zero.signed_accrued_amount == 0
    assert zero.clean_price_per100 == result.clean_price_per100


def test_zero_coupon_issue_floor_and_weekend_redemption_against_quantlib():
    issue = date(2025, 4, 15)
    maturity = date(2026, 4, 11)  # Saturday
    spec = contract(coupon_terms=None, issue_date=issue, maturity_date=maturity, redemption_per100=95)
    result = price_bond(spec, market(rate=-.01))
    with ql_date(ASOF):
        independent = ql.ZeroCouponBond(2, ql.TARGET(), FACE, qd(maturity), ql.Following, 95, qd(issue))
        independent.setPricingEngine(ql.DiscountingBondEngine(ql_flat(ASOF, -.01)))
        assert result.settlement_date == issue == pd(independent.settlementDate())
        assert result.maturity_date == date(2026, 4, 13)
        assert result.signed_npv == pytest.approx(independent.NPV(), abs=1e-8)
        assert result.clean_price_per100 == pytest.approx(independent.cleanPrice(), abs=1e-12)
    assert result.accrued_per100 == 0
    assert result.cashflows[0].signed_amount == FACE * .95


def test_reporting_distinguishes_payment_before_settlement_and_matured_bonds():
    maturity = date(2025, 4, 10)
    spec = contract(coupon_terms=None, maturity_date=maturity)
    result = price_bond(spec, market())
    assert result.settlement_date > maturity
    assert result.signed_npv > 0  # held coupon/redemption before spot settlement
    assert result.signed_settlement_value == result.dirty_price_per100 == result.clean_price_per100 == 0
    assert result.cashflows[0].before_settlement
    paid = price_bond(spec, market(asof=maturity))
    assert paid.signed_npv == paid.signed_settlement_value == paid.accrued_per100 == 0
    assert not paid.cashflows
    included = price_bond(spec, market(asof=maturity), include_reference_date_flows=True)
    assert included.signed_npv == FACE
    same_day = price_bond(replace(spec, settlement_days=0), market(asof=maturity),
                          include_reference_date_flows=True)
    assert same_day.signed_settlement_value == FACE
    assert same_day.dirty_price_per100 == same_day.clean_price_per100 == 0


def test_term_floating_bond_dual_curve_known_fixing_and_accrued_matches_quantlib():
    asof = date(2025, 4, 9)
    index_name = "EUR-EURIBOR-6M"
    with ql_date(asof):
        index = ql.Euribor6M(ql_flat(asof, .046))
        known = index.fixingDate(qd(ISSUE))
        # The active coupon requires only its actual historical fixing.
        history = {(index_name, pd(known)): .031}
        spec = contract(coupon_terms=coupon_terms(fixed_rate=None, index_name=index_name,
                                                  spread=.004, fixing_days=2))
        inputs = market(asof, fixings=history)
        before_date = ql.Settings.instance().evaluationDate
        result = price_bond(spec, inputs, projection_curve_id="forecast")
        assert ql.Settings.instance().evaluationDate == before_date
        schedule = ql.Schedule(qd(ISSUE), qd(END), ql.Period("6M"), ql.TARGET(),
                               ql.Following, ql.Following, ql.DateGeneration.Forward, False)
        assert not index.hasHistoricalFixing(known)
        index.addFixing(known, .031)
        try:
            reference = ql.FloatingRateBond(2, FACE, schedule, index,
                ql.ActualActual(ql.ActualActual.ISDA), ql.Following, 2, [1], [.004],
                redemption=100.0, issueDate=qd(ISSUE))
            ql.setCouponPricer(reference.cashflows(), ql.BlackIborCouponPricer())
            reference.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof, .021)))
            assert result.signed_npv == pytest.approx(reference.NPV(), abs=1e-7)
            assert result.clean_price_per100 == pytest.approx(reference.cleanPrice(), abs=1e-10)
            assert result.accrued_per100 == pytest.approx(reference.accruedAmount(), abs=1e-10)
        finally:
            index.clearFixings()
    assert result.cashflows[0].fixing_source == "global"
    assert result.cashflows[0].fixing_value == .031
    assert result.cashflows[0].coupon_rate == .035
    assert any(row.fixing_source == "projected" for row in result.cashflows)
    assert result.reference_curve_identity != result.projection_curve_identity
    with pytest.raises(ValueError, match="missing required historical fixing"):
        price_bond(spec, market(asof), projection_curve_id="forecast")


def test_paid_floating_coupons_do_not_demand_old_fixings():
    spec = contract(coupon_terms=coupon_terms(fixed_rate=None, index_name="EUR-EURIBOR-6M"))
    result = price_bond(spec, market(asof=date(2028, 1, 1)), projection_curve_id="forecast")
    assert result.signed_npv == 0 and not result.cashflows


def test_overnight_frn_uses_shared_compounded_coupon_and_ore_accrued_rule():
    # GBP and distinct curve IDs exercise source-independent market roles.
    asof = date(2025, 4, 9)
    start, end = date(2025, 4, 7), date(2025, 7, 7)
    terms = coupon_terms(start=start, end=end, tenor="3M", calendar="UK",
                         payment_calendar="UK", coupon_day_count="ACT/365F", fixed_rate=None,
                         index_name="GBP-SONIA", spread=.002)
    spec = contract(currency="GBP", issue_date=start, maturity_date=end,
                    settlement_calendar="UK", coupon_terms=terms)
    inputs = market(asof, "GBP", fixings={("GBP-SONIA", start): .035,
                                                ("GBP-SONIA", start + timedelta(days=1)): .036})
    result = price_bond(spec, inputs, projection_curve_id="forecast", today_fixing="projected")
    with ql_date(asof):
        index = ql.Sonia(ql_flat(asof, .046))
        for (_, day), value in inputs.fixings.items():
            index.addFixing(qd(day), value)
        try:
            coupon = ql.OvernightIndexedCoupon(qd(end), FACE, qd(start), qd(end), index,
                                               1.0, .002, dayCounter=ql.Actual365Fixed())
            bond = ql.Bond(2, ql.UnitedKingdom(), qd(start), ql.Leg([coupon]))
            bond.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof, .021)))
            assert result.signed_npv == pytest.approx(bond.NPV(), abs=1e-7)
            assert result.cashflows[0].signed_amount == pytest.approx(coupon.amount(), abs=1e-7)
            # Native QuantExt accrual uses full coupon rate through settlement,
            # not QuantLib's partial compounded amount.
            assert result.signed_accrued_amount == pytest.approx(
                FACE * coupon.rate() * (result.settlement_date - start).days / 365, abs=1e-8)
        finally:
            index.clearFixings()


def test_credit_zero_hazard_agrees_and_flat_hazard_recovery_matches_closed_form():
    asof = date(2025, 1, 2)
    maturity = asof + timedelta(days=730)
    riskfree = contract(issue_date=asof, maturity_date=maturity, settlement_days=0,
                        coupon_terms=None, currency="CHF", settlement_calendar="CHF")
    inputs = market(asof, "CHF", .03)
    credit_spec = replace(riskfree, credit_curve_id="issuer-A")
    def credit(rate):
        return BondCreditTerms("issuer-A", HazardRateNodes("issuer-A", asof, "ACT/365F",
            (asof, asof + timedelta(days=365 * 10)), (rate, rate), "error", "synthetic hazard"), .4)
    riskfree_result = price_bond(riskfree, inputs)
    zero = price_bond(credit_spec, inputs, credit=credit(0))
    assert zero.signed_npv == riskfree_result.signed_npv
    assert zero.signed_recovery_npv == 0
    # Actual payment/business-day adjustment controls the integration horizon.
    result = price_bond(credit_spec, inputs, credit=credit(.05), recovery_timestep="2D")
    T = (result.maturity_date - asof).days / 365
    analytic = FACE * (exp(-.08 * T) + .4 * .05 / .08 * (1 - exp(-.08 * T)))
    assert result.signed_npv == pytest.approx(analytic, abs=.01)
    assert result.signed_recovery_npv > 0
    assert result.signed_npv < riskfree_result.signed_npv


def test_risky_coupon_bond_ore_midpoint_recovery_and_income_curve_spread():
    inputs = market(rate=.02)
    spec = contract(credit_curve_id="issuer-B", income_curve_id="income")
    hazard = .04
    credit = BondCreditTerms("issuer-B", SurvivalProbabilityNodes("issuer-B", ASOF,
        "ACT/365F", (ASOF, ASOF + timedelta(days=365 * 10)), (1.0, exp(-hazard * 10)),
        "error", "synthetic survival"), .35)
    result = price_bond(spec, inputs, credit=credit, security_spread=.012, spread_on_income_curve=False)
    # Independent ORE engine algebra over original coupon dates and interval
    # recovery. Reference + spread discounts flows, separate income does not.
    with ql_date(ASOF):
        schedule = ql.Schedule(qd(ISSUE), qd(END), ql.Period("6M"), ql.TARGET(),
            ql.Following, ql.Following, ql.DateGeneration.Forward, False)
        native_bond = ql.FixedRateBond(2, FACE, schedule, [.03], ql.ActualActual(ql.ActualActual.ISDA),
            ql.Following, 100, qd(ISSUE), ql.TARGET())
        disc = ql_flat(ASOF, .032)
        survival = ql.FlatHazardRate(qd(ASOF), ql.QuoteHandle(ql.SimpleQuote(hazard)), ql.Actual365Fixed())
        contract_pv = fsum(cf.amount() * disc.discount(cf.date()) * survival.survivalProbability(cf.date())
                           for cf in native_bond.cashflows() if cf.date() > qd(ASOF))
        recovery_pvs = []
        for cf in native_bond.cashflows():
            coupon = ql.as_coupon(cf)
            if coupon is None or cf.date() <= qd(ASOF):
                continue
            start, end = max(qd(ASOF), coupon.accrualStartDate()), coupon.accrualEndDate()
            midpoint = start + (end - start) // 2
            recovery_pvs.append(.35 * FACE * survival.defaultProbability(start, end) * disc.discount(midpoint))
        npv = contract_pv + fsum(recovery_pvs)
        settl = native_bond.settlementDate()
        settlement = npv / (ql_flat(ASOF, .03).discount(settl) * survival.survivalProbability(settl))
        assert result.signed_recovery_npv == pytest.approx(fsum(recovery_pvs), abs=1e-8)
        assert result.signed_npv == pytest.approx(npv, abs=1e-8)
        assert result.signed_settlement_value == pytest.approx(settlement, abs=1e-8)
    assert result.credit_curve_id == "issuer-B"
    assert result.reference_curve_identity != result.income_curve_identity


def test_fail_closed_wrong_market_roles_and_invalid_terms():
    with pytest.raises(ValueError, match="wrong currency"):
        price_bond(contract(), market(currency="GBP"))
    with pytest.raises(ValueError, match="missing bond curve"):
        price_bond(contract(reference_curve_id="unavailable"), market())
    with pytest.raises(ValueError, match="credit role"):
        price_bond(contract(credit_curve_id="missing-credit"), market())
    with pytest.raises(ValueError, match="receiver coupons.*no leg principal exchanges"):
        contract(coupon_terms=coupon_terms(notional_initial_exchange=True))
    with pytest.raises(ValueError, match="index currency"):
        contract(currency="GBP", coupon_terms=coupon_terms(fixed_rate=None, index_name="EUR-EURIBOR-6M"))
    frn = contract(coupon_terms=coupon_terms(fixed_rate=None, index_name="EUR-EURIBOR-6M"))
    with pytest.raises(ValueError, match="explicit projection curve"):
        price_bond(frn, market())
