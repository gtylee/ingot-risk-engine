import math
from dataclasses import replace
from datetime import date

import pytest
import QuantLib as ql

from ingot.cashflows.ore_swap import SwapLegInput
from ingot.cashflows.schedules import ScheduleTerms
from ingot.conventions.inflation import inflation_fixing_scope, inflation_index
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.market.inflation import InflationCurve, InflationSeasonality, InflationSwapMarket
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.inflation_curve import InflationQuote, build_inflation_curve
from ingot.market_builders.inflation_scenarios import sample_inflation_risk_grid
from ingot.products.inflation_terms import InflationLegContract, InflationSwapContract
from ingot.products.inflation_swap import price_inflation_swap


def _nominal(asof, currency, identity, rate=0.015):
    end = date(asof.year + 30, asof.month, asof.day)
    return DatedCurve(identity, currency, ((asof, 1.0), (end, math.exp(-rate * ((end - asof).days / 365)))),
                      extrapolate=True)


def _history(asof, lag="2M"):
    qasof = ql.Date.from_date(asof)
    start = ql.inflationPeriod(qasof - ql.Period(lag) - ql.Period("24M"), ql.Monthly)[0]
    return tuple(((start + ql.Period(i, ql.Months)).to_date(), 120 + i * 0.2) for i in range(25))


def _bootstrap(name, ccy, kind, *, quotes=None, history=None, nominal=None):
    asof = date(2025, 2, 5)
    return build_inflation_curve(
        curve_id="selected/" + kind, index_name=name, currency=ccy, asof=asof, kind=kind,
        observation_lag="2M", helper_lag="2M", day_count="ACT/ACT",
        helper_day_count="30/360", helper_calendar="UK" if ccy == "GBP" else ("ZAR" if ccy == "ZAR" else "TARGET"),
        helper_convention="ModifiedFollowing", interpolation="Flat", base_rate=0.01,
        accuracy=1e-12,
        quotes=quotes or tuple(InflationQuote(t, t, v) for t, v in (("1Y", .022), ("2Y", .025), ("5Y", .028))),
        history=history or _history(asof), nominal_curve=nominal or _nominal(asof, ccy, "calibration"),
        seasonality=InflationSeasonality(date(2024, 1, 1), (1.01, 1/1.01, *(1.0,)*10)),
        extrapolate=True, provenance="synthetic-raw",
    )


@pytest.mark.parametrize("index,ccy,kind", [("UKRPI", "GBP", "ZC"), ("EUHICPXT", "EUR", "YY")])
def test_quote_bootstrap_and_detached_seasonal_curve(index, ccy, kind):
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    built = _bootstrap(index, ccy, kind)
    assert built.max_abs_quote_residual < 1e-11
    assert built.curve.base_date == date(2024, 12, 1)
    assert built.curve.base_cpi == pytest.approx(124.8)
    assert len(built.curve.knots) == 4
    assert built.curve.seasonality is not None
    assert not ql.Date() == ql.Date.from_date(built.curve.asof)
    assert settings.evaluationDate == old_date
    grid = sample_inflation_risk_grid(built.curve, ("1Y", "2Y", "3Y"),
                                     (date(2026, 2, 5), date(2027, 2, 5), date(2028, 2, 5)),
                                     aligned=False)
    assert grid.curve.knots[0][1] == grid.curve.knots[1][1]
    bumped = grid.bump("1Y", .0001)
    assert bumped.knots[0][1] == bumped.knots[1][1] == pytest.approx(grid.rates[0] + .0001)
    assert bumped.knots[2:] == grid.curve.knots[2:]
    assert bumped.source_identity != grid.curve.source_identity
    assert grid.curve.history == built.curve.history


def test_zc_explicit_foreign_nominal_identity_and_yy_currency_guard():
    asof = date(2025, 2, 5)
    local = _nominal(asof, "ZAR", "zar-calibration", .07)
    foreign = _nominal(asof, "USD", "usd-calibration", .03)
    first = _bootstrap("ZACPI", "ZAR", "ZC", nominal=local)
    second = _bootstrap("ZACPI", "ZAR", "ZC", nominal=foreign)
    assert first.curve.knots == second.curve.knots
    assert first.nominal_curve_identity == local.resolve(asof).source_identity
    assert second.nominal_curve_identity == foreign.resolve(asof).source_identity
    assert first.nominal_curve_identity != second.nominal_curve_identity
    assert second.max_abs_quote_residual < 1e-11
    with pytest.raises(ValueError, match="invalid inflation recipe or nominal curve"):
        _bootstrap("ZACPI", "ZAR", "YY", nominal=foreign)
    assert ql.SouthAfrica().holidayList(ql.Date(1, 1, 2025), ql.Date(31, 12, 2025))


def _terms(start, end, ccy, *, payer, notional=1e6, index=None, tenor="1Y"):
    calendar = "US" if ccy == "USD" else ("UK" if ccy == "GBP" else "TARGET")
    return ScheduleTerms(start, end, tenor, calendar, "Following", "Following",
                         "Forward", False, 0, calendar, "Following", "ACT/365F",
                         notional, payer, fixed_rate=0.0 if index is None else None,
                         index_name=index)


def test_cpi_coupon_amount_on_distinct_curve_roles_and_contract_base():
    asof = date(2024, 12, 2)
    # One-year observation exactly from Oct 2024 to Oct 2025.
    curve = InflationCurve("CPI", "USCPI", "USD", asof, "ZC", date(2024, 10, 1), "2M",
                           "ACT/365F", ((date(2024, 10, 1), .03), (date(2027, 10, 1), .03)),
                           ((date(2024, 10, 1), 120.0),), None, True, "explicit")
    infl = InflationLegContract(
        2, "USD", "CPI", "USCPI", _terms(date(2024, 12, 9), date(2025, 12, 2), "USD", payer=False),
        "2M", "Flat", base_cpi=100, fixed_rate=.02)
    floating = SwapLegInput("CPI", 1, "USD", _terms(date(2024, 12, 9), date(2025, 12, 2), "USD",
                                                   payer=True, index="USD-LIBOR-3M", tenor="3M"))
    contract = InflationSwapContract("CPI", infl, floating)
    market = InflationSwapMarket("role", _nominal(asof,"USD","discount", .015),
                                 _nominal(asof,"USD","projection", .025),
                                 "USD-LIBOR-3M", curve, {}, "explicit")
    value = price_inflation_swap(contract, market)
    coupon = next(r for r in value.cashflows if r.flow_type == "Inflation")
    assert coupon.fixing_date == date(2025, 10, 2)
    assert coupon.fixing_value == pytest.approx(120*1.03, abs=1e-10)
    assert coupon.coupon_rate == pytest.approx(.02*120*1.03/100)
    assert coupon.signed_amount == pytest.approx(1e6*coupon.accrual_fraction*coupon.coupon_rate)
    assert coupon.signed_npv == pytest.approx(coupon.signed_amount*coupon.discount_factor)
    assert value.npv == pytest.approx(sum(row.signed_npv for row in value.cashflows))
    assert all(row.flow_type != "Notional" for row in value.cashflows)
    assert coupon.forward_source_identity == curve.source_identity
    assert coupon.discount_source_identity != value.cashflows[0].forward_source_identity
    reversed_leg = replace(infl, schedule=replace(infl.schedule, payer=True, notional=2e6))
    reversed_floating = replace(floating, terms=replace(floating.terms, payer=False, notional=2e6))
    assert price_inflation_swap(InflationSwapContract("CPI", reversed_leg, reversed_floating),
                               market).npv == pytest.approx(-2*value.npv, abs=1e-8)
    with pytest.raises(ValueError, match="roles do not match"):
        price_inflation_swap(contract, replace(market, inflation_curve=replace(curve, kind="YY")))


def test_historical_cpi_and_missing_required_history_fail_closed():
    asof = date(2025, 6, 10)
    curve = InflationCurve("CPI", "UKRPI", "GBP", asof, "ZC", date(2025, 4, 1), "2M",
                           "ACT/365F", ((date(2025, 4, 1), .03), (date(2027, 4, 1), .03)),
                           ((date(2025, 4, 1), 125.0),), None, True, "explicit")
    leg = InflationLegContract(2, "GBP", "CPI", "UKRPI",
                                _terms(date(2024, 6, 18), date(2025, 6, 18), "GBP", payer=False),
                                "2M", "AsIndex", base_cpi=100, fixed_rate=.02)
    fl = SwapLegInput("T", 1, "GBP", _terms(date(2025, 7, 1), date(2026, 7, 1), "GBP",
                                           payer=True, index="GBP-LIBOR-6M", tenor="6M"))
    contract = InflationSwapContract("T", leg, fl)
    market = InflationSwapMarket("role", _nominal(asof,"GBP","discount"),
                                 _nominal(asof,"GBP","projection"),
                                 "GBP-LIBOR-6M", curve, {}, "explicit")
    result = price_inflation_swap(contract, market)
    coupon = next(r for r in result.cashflows if r.flow_type == "Inflation")
    assert coupon.fixing_source == "global"
    assert coupon.fixing_value == 125.0
    assert coupon.signed_amount == pytest.approx(25000.0)
    assert 0 < coupon.signed_accrued_amount < coupon.signed_amount
    # Linear interpolation uses the two monthly CPI observations, not a
    # smoothed nominal forward or a single-period fixing.
    linear_contract = replace(contract, inflation_leg=replace(leg, interpolation="Linear"))
    linear_curve = replace(curve, history=((date(2025,4,1),125.0),(date(2025,5,1),126.0)))
    linear = next(r for r in price_inflation_swap(linear_contract, replace(market, inflation_curve=linear_curve)).cashflows
                  if r.flow_type == "Inflation")
    assert linear.fixing_value == pytest.approx(125+17/30)
    assert linear.fixing_source == "global"
    with pytest.raises(ValueError, match="base-month fixing"):
        replace(curve, history=((date(2025,3,1),124.0),))
    with pytest.raises(UnsupportedInputError, match="coupon-only"):
        replace(leg, schedule=replace(leg.schedule, notional_final_exchange=True))
    with pytest.raises(UnsupportedInputError, match="unsupported named"):
        replace(curve, index_name="UNKNOWN")


def test_ql_state_restores_prior_index_history_on_success_and_bootstrap_failure():
    settings = ql.Settings.instance()
    date_before = settings.evaluationDate
    named = inflation_index("UKRPI")
    with inflation_fixing_scope(date(2026, 6, 5), "UKRPI", ((date(2026,4,1),999.0),)):
        snapshot = tuple(zip(named.timeSeries().dates(), named.timeSeries().values()))
        _bootstrap("UKRPI", "GBP", "ZC")
        assert tuple(zip(named.timeSeries().dates(), named.timeSeries().values())) == snapshot
        assert settings.evaluationDate == ql.Date(5,6,2026)
        with pytest.raises(RuntimeError):
            _bootstrap("UKRPI", "GBP", "ZC", quotes=(
                InflationQuote("one", "1Y", .02), InflationQuote("duplicate", "12M", .03)))
        assert tuple(zip(named.timeSeries().dates(), named.timeSeries().values())) == snapshot
        assert settings.evaluationDate == ql.Date(5,6,2026)
    assert settings.evaluationDate == date_before


def test_central_gbp_two_week_deposit_index_matches_quantlib():
    actual = make_index("GBP-LIBOR-2W")
    oracle = ql.GBPLibor(ql.Period("2W"))
    assert actual.tenor() == oracle.tenor()
    assert actual.fixingCalendar() == oracle.fixingCalendar()
    assert actual.fixingDays() == oracle.fixingDays()
    assert actual.dayCounter() == oracle.dayCounter()
    assert actual.businessDayConvention() == oracle.businessDayConvention()
    assert actual.endOfMonth() == oracle.endOfMonth()


def test_yy_historical_ratio_uses_cpi_history_and_gearing_spread():
    asof = date(2025, 6, 10)
    curve = InflationCurve("YY", "EUHICPXT", "EUR", asof, "YY", date(2025, 4, 1), "2M",
                           "ACT/365F", ((date(2025, 4, 1), .025), (date(2027, 4, 1), .025)),
                           ((date(2024, 4, 1), 100.0), (date(2025, 4, 1), 104.0)),
                           None, True, "explicit")
    leg = InflationLegContract(2, "EUR", "YY", "EUHICPXT",
                               _terms(date(2024, 6, 18), date(2025, 6, 18), "EUR", payer=False),
                               "2M", "AsIndex", fixing_days=2, gearing=.5, spread=.001)
    floating = SwapLegInput("YY", 1, "EUR", _terms(date(2025, 7, 1), date(2026, 7, 1), "EUR",
                                                 payer=True, index="EUR-EURIBOR-6M", tenor="6M"))
    contract = InflationSwapContract("YY", leg, floating)
    market = InflationSwapMarket("role", _nominal(asof,"EUR","discount"),
                                 _nominal(asof,"EUR","projection"),
                                 "EUR-EURIBOR-6M", curve, {}, "explicit")
    coupon = next(r for r in price_inflation_swap(contract,market).cashflows
                  if r.flow_type == "Inflation")
    assert coupon.fixing_date == date(2025,4,16)
    assert coupon.fixing_source == "global"
    assert coupon.fixing_value == pytest.approx(.04)
    assert coupon.coupon_rate == pytest.approx(.5*.04+.001)
    with pytest.raises(RuntimeError, match="Missing"):
        price_inflation_swap(contract, replace(market, inflation_curve=replace(
            curve, history=((date(2025,4,1),104.0),))))


def test_ore_product_parser_rejects_unrepresented_inflation_terms():
    from ingot.adapters.product_inputs.ore_inflation_swap import read_ore_inflation_swaps

    common = """<Payer>{payer}</Payer><Currency>GBP</Currency>
      <Notionals><Notional>1000000</Notional></Notionals><DayCounter>ACT/365F</DayCounter>
      <PaymentConvention>Following</PaymentConvention><ScheduleData><Rules>
      <StartDate>2025-07-01</StartDate><EndDate>2027-07-01</EndDate><Tenor>{tenor}</Tenor>
      <Calendar>UK</Calendar><Convention>Following</Convention><TermConvention>Following</TermConvention>
      <Rule>Forward</Rule></Rules></ScheduleData>"""
    floating = ("<LegData><LegType>Floating</LegType>" + common.format(payer="true",tenor="6M")
                + "<FloatingLegData><Index>GBP-LIBOR-6M</Index></FloatingLegData></LegData>")
    infl = ("<LegData><LegType>CPI</LegType>" + common.format(payer="false",tenor="1Y")
            + "<CPILegData><Index>UKRPI</Index><Rates><Rate>0.02</Rate></Rates>"
              "<BaseCPI>210</BaseCPI><ObservationLag>2M</ObservationLag><Interpolation>AsIndex</Interpolation>"
              "</CPILegData></LegData>")
    xml = "<Portfolio><Trade id='T'><TradeType>Swap</TradeType><SwapData>"+floating+infl+"</SwapData></Trade></Portfolio>"
    (contract,) = read_ore_inflation_swaps(xml)
    assert contract.inflation_leg.base_cpi == 210
    assert len(contract.inflation_leg.coupons) == 2
    with pytest.raises(UnsupportedInputError, match="unsupported or duplicate"):
        read_ore_inflation_swaps(xml.replace("</CPILegData>","<Caps><Cap>0.04</Cap></Caps></CPILegData>"))
    with pytest.raises(UnsupportedInputError):
        read_ore_inflation_swaps(xml.replace("<BaseCPI>210</BaseCPI>","<BaseCPI>210</BaseCPI><BaseCPI>211</BaseCPI>"))


@pytest.mark.parametrize("kind,ore_type", [
    ("ZERO_INFLATION_CURVE","ZeroInflationCurve"),("YOY_INFLATION_CURVE","YoYInflationCurve"),
])
def test_generic_repricing_accepts_only_explicit_inflation_built_nodes(kind,ore_type):
    from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
    from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
    from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities

    key = RiskFactorKey(kind,"INDEX",{"tenor":"5Y"})
    shift = ResolvedShift(key,OREFactorLabel(ore_type,"INDEX",0),BuiltNodeKey("selected/INDEX/5Y"),
                          "InflationIndexCurves","zero_rate","decimal","EUR","inflation",
                          .0001,"absolute","forward")
    result = reprice_factor_sensitivities(shifts=(shift,),base_values={key:.02},compute_gamma=True,
        evaluate=lambda nodes:ScenarioValuation(1000*nodes[key],"typed"))
    assert result.factors[0].delta_pnl == pytest.approx(.1)
    assert result.factors[0].gamma_pnl == pytest.approx(0,abs=1e-12)
    unsupported=RiskFactorKey("UNBOUND_CURVE","INDEX",{"tenor":"5Y"})
    with pytest.raises(UnsupportedSensitivityError,match="supported quote or built node"):
        reprice_factor_sensitivities(shifts=(replace(shift,key=unsupported),),
            base_values={unsupported:.02},compute_gamma=True,
            evaluate=lambda nodes:ScenarioValuation(1000*nodes[unsupported],"typed"))
