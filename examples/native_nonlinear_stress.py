"""Synthetic nonlinear stress: exact native HW/G2, TF/CRR and equity options.

No model calibration occurs. Tree fidelity is explicit and independent from
the physical stress domain. The callable curve may twist; the convertible
risk-free and dividend curves each move as one flat level.
"""
from dataclasses import replace
from datetime import date, timedelta
from math import exp

from ingot.cashflows.schedules import ScheduleTerms, compile_schedule
from ingot.domain.analytics_request import Portfolio
from ingot.domain.context import ValuationContext
from ingot.domain.equity_option import EquityOptionContract
from ingot.market.convertible_bond import IssuerCreditSpreadQuote
from ingot.market.equity_option import EquityBlackVolatilityPoint, EquitySpotQuote
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import DatedCurve, MarketConfiguration, MarketInputs
from ingot.market.native_product_inputs import (
    NativeBondSecuritySettings, NativeCallableBondModelSelection, NativeConvertibleSettings,
    NativeEquityMarketSelection, NativeProductMarketInputs,
)
from ingot.products.bond_terms import BondContract
from ingot.products.callable_bond_terms import BondExercise, CallableBondContract, G2CallableModel, HullWhiteCallableModel
from ingot.products.convertible_terms import ConvertibleBondContract
from ingot.stress import (
    BasisPoints, CreditLimit, EquityLimit, FxLimit, Percent, RatesLimit,
    StressCandidate, StressDomain, VolatilityLimit,
)
from ingot.stress.pricing_plan import prepare_nonlinear_stress_market, search_nonlinear_stress_candidates


def inputs(*, fine=False):
    asof = date(2025, 4, 9)

    def curve(name, ccy, rates):
        days = (365, 730, 1460)
        return DatedCurve(curve_id=name, currency=ccy, knots=(
            (asof, 1.), *((asof + timedelta(days=d), exp(-r*d/365.))
                          for d, r in zip(days, rates, strict=True))))

    def bond(trade_id, security_id, ccy, issue, maturity, calendar, holdings,
             reference, *, face, coupon, settlement):
        terms = ScheduleTerms(start=issue, end=maturity, tenor="6M",
            calendar=calendar, convention="Following", term_convention="Following",
            rule="Forward", end_of_month=False, payment_lag=0, payment_calendar=calendar,
            payment_convention="Following",
            coupon_day_count="ACT/ACT" if calendar == "TARGET" else "ACT/365F",
            notional=face, payer=False, fixed_rate=coupon)
        return BondContract(trade_id=trade_id, security_id=security_id, currency=ccy,
            issue_date=issue, maturity_date=maturity, settlement_days=settlement,
            settlement_calendar=calendar, face_amount=face, holdings=holdings,
            reference_curve_id=reference, coupon_terms=terms)

    issuer_call = bond("long-callable", "issuer-a", "EUR", date(2024,11,18), date(2027,11,18),
                       "TARGET", 1.5, "eur-reference", face=150_000., coupon=.035, settlement=2)
    holder_put = replace(issuer_call, trade_id="short-puttable", security_id="issuer-b", holdings=-.7)
    event = date(2026,5,18)
    call = CallableBondContract(bond=issuer_call,
        exercises=(BondExercise(exercise_date=event, exercise_type="Call", price_per100=100.),))
    put = CallableBondContract(bond=holder_put,
        exercises=(BondExercise(exercise_date=event, exercise_type="Put", price_per100=102.),))

    convertible_bond = bond("long-convertible", "issuer-c", "GBP", date(2024,4,9), date(2027,4,9),
                            "UK", 1.2, "gbp-riskfree", face=100_000., coupon=.03, settlement=0)
    expiry = compile_schedule(terms=convertible_bond.coupon_terms)[-1].payment_date
    convert = ConvertibleBondContract(bond=convertible_bond, underlying_id="SyntheticShares",
        conversion_ratio=2000., exercise_date=expiry)
    short_convert = replace(convert,
        bond=replace(convertible_bond, trade_id="short-convertible", holdings=-.35))
    option = EquityOptionContract(trade_id="short-equity-put", counterparty="synthetic-cp",
        netting_set="synthetic-net", underlying_id="SyntheticShares", currency="GBP",
        expiry=expiry, option_type="Put", strike=48., quantity=3000., position=-1)
    spot = EquitySpotQuote(quote_id="equity-spot", underlying_id="SyntheticShares", currency="GBP",
        asof=asof, value=48.)
    point = EquityBlackVolatilityPoint(quote_id="equity-vol", underlying_id="SyntheticShares",
        currency="GBP", asof=asof, expiry=expiry, strike=48., volatility=.22, day_count="ACT/365F")
    equity = NativeEquityMarketSelection(configuration_id="selected-equity", spot=spot,
        volatility_points=(point,), discount_curve_id="gbp-riskfree", dividend_curve_id="gbp-dividend",
        provenance="synthetic selected point")
    products = NativeProductMarketInputs(
        bond_security=(NativeBondSecuritySettings(security_id="issuer-a", security_spread=.003),
                       NativeBondSecuritySettings(security_id="issuer-b", security_spread=.001)),
        callable_models=(
            NativeCallableBondModelSelection(security_id="issuer-a",
                model=HullWhiteCallableModel(mean_reversion=.03, volatility=.01,
                    time_steps=400 if fine else 200)),
            NativeCallableBondModelSelection(security_id="issuer-b",
                model=G2CallableModel(mean_reversion_a=.03, volatility_a=.01, mean_reversion_b=.07,
                    volatility_b=.008, correlation=-.35, time_steps=160 if fine else 80))),
        equities=(equity,),
        convertibles=(NativeConvertibleSettings(configuration_id="TF-CRR",
            issuer_spread=IssuerCreditSpreadQuote(quote_id="issuer-spread-c", security_id="issuer-c",
                currency="GBP", asof=asof, spread=.015),
            volatility_quote_id=point.quote_id, time_steps=1024 if fine else 512,
            provenance="synthetic issuer spread"),))
    return dict(portfolio=Portfolio(trades=(call, short_convert, put, convert, option)),
        context=ValuationContext(asof=asof, base_currency="GBP"),
        market_inputs=MarketInputs(asof=asof, curves=(
            curve("eur-reference", "EUR", (.02, .025, .03)),
            curve("gbp-riskfree", "GBP", (.03, .03, .03)),
            curve("gbp-dividend", "GBP", (.01, .01, .01))), fixings={},
            provenance="synthetic exact stress dated curves"),
        market_configuration=MarketConfiguration(configuration_id="stress", discount_curves={},
            projection_curves={}),
        product_market=products,
        spots=(FxSpotQuote(base_currency="GBP", quote_currency="EUR", rate=1.17,
            provenance="synthetic oriented FX spot", asof=asof),))


def build(*, fine=False):
    source = inputs(fine=fine)
    prepared = prepare_nonlinear_stress_market(**source)
    domain = StressDomain.from_portfolio(portfolio=source["portfolio"], market=prepared.market, limits=(
        RatesLimit(move=BasisPoints(lower=-400., upper=500.)),
        CreditLimit(move=BasisPoints(lower=0., upper=300.)),
        FxLimit(move=Percent(lower=-20., upper=20.)),
        EquityLimit(move=Percent(lower=-50., upper=50.)),
        VolatilityLimit(move=Percent(lower=-50., upper=50.)),
    ))
    # Severe but feasible joint moves. Callable curve twist uses its original
    # dated coordinate, not a raw quote. No hand-fit search or price proxy.
    twist = dict(zip((day.isoformat() for day, _ in source["market_inputs"].curves[0].knots[1:]),
                     (-400., 100., 350.), strict=True))
    down = tuple(twist[key.coordinate_value("date")] if key.qualifier == "eur-reference" else
                 {"ZERO_RATE": -250., "CREDIT_SPREAD": 300., "FX_SPOT": 20.,
                  "EQUITY_SPOT": -50., "EQUITY_VOLATILITY": 50., "VOLATILITY": 50.}[key.kind]
                 for key in domain.factor_keys)
    up = tuple({"ZERO_RATE": 500., "CREDIT_SPREAD": 0., "FX_SPOT": -20.,
                "EQUITY_SPOT": 50., "EQUITY_VOLATILITY": -50., "VOLATILITY": -50.}[key.kind]
               for key in domain.factor_keys)
    candidates = (StressCandidate(candidate_id="equity-down-credit-wide", coordinates=down),
                  StressCandidate(candidate_id="rates-up-equity-up", coordinates=up))
    return prepared, domain, candidates


if __name__ == "__main__":
    prepared, domain, candidates = build()
    result = search_nonlinear_stress_candidates(domain=domain, prepared=prepared, candidates=candidates)
    print(f"Native source NPV {result.reporting_currency} {result.base.npv:,.2f}")
    for row in result.evaluations:
        print(f"{row.candidate_id}: NPV {row.valuation.npv:,.2f}, loss {row.loss:,.2f}")
    selected = result.selected
    for trade in prepared.plan.evaluate_trades(selected.physical_values).trades:
        print(f"{trade.trade_id:20} {trade.currency} {trade.local_npv:12,.2f} -> "
              f"{result.reporting_currency} {trade.reporting_npv:12,.2f}")
