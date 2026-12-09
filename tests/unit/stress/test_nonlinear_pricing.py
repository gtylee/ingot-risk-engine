"""Independent fresh QL nonlinear stress checks and source authentication."""
from dataclasses import replace
from datetime import date
from math import exp, fsum, sqrt
from pathlib import Path
from runpy import run_path

import pytest
import QuantLib as ql

from ingot.api import run
from ingot.domain.analytics_request import AnalyticsRequest, AnalyticsSelection, Portfolio
from ingot.domain.context import ValuationContext
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.convertible_bond import ConvertibleBondMarket
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import DatedCurve
from ingot.products.callable_bond_terms import HullWhiteCallableModel
from ingot.stress import StressCandidate, StressObjective, search_stress_candidates
from ingot.stress.pricing_plan import (
    NonlinearStressMarket, prepare_nonlinear_stress_market, search_nonlinear_stress_candidates,
)
from tests.unit.products.test_callable_bond import ql_date
from tests.unit.products.test_convertible_bond import _ql_reference


EXAMPLE = run_path(str(Path(__file__).resolve().parents[3] / "examples/native_nonlinear_stress.py"))


def _value(levels, kind, qualifier, **coordinates):
    matches = [value for key, value in levels.items() if key.kind == kind and key.qualifier == qualifier
               and all(key.coordinate_value(label) == str(coord) for label, coord in coordinates.items())]
    assert len(matches) == 1
    return matches[0]


def _shifted_curve(source, levels):
    # Independent reconstruction from the explicit physical state, on the
    # synthetic ACT/365F curve clock. Never consume private plan rebuilders.
    asof = source.knots[0][0]
    flat = [value for key, value in levels.items() if key.kind == "ZERO_RATE"
            and key.qualifier == source.curve_id and key.coordinate_value("shape") == "flat"]
    nodes = [(asof, 1.)]
    for day, _ in source.knots[1:]:
        rate = flat[0] if flat else _value(levels, "ZERO_RATE", source.curve_id, date=day.isoformat())
        nodes.append((day, exp(-rate * (day-asof).days/365.)))
    return replace(source, knots=tuple(nodes))


def _ql_curve(curve, spread=0.):
    base = ql.DiscountCurve([ql.Date.from_date(day) for day, _ in curve.knots],
                            [df for _, df in curve.knots], ql.Actual365Fixed())
    if spread:
        return ql.YieldTermStructureHandle(ql.ZeroSpreadedTermStructure(
            ql.YieldTermStructureHandle(base), ql.QuoteHandle(ql.SimpleQuote(spread))))
    return ql.YieldTermStructureHandle(base)


def _ql_callable(contract, model, curve, spread, asof):
    bond = contract.bond
    terms = bond.coupon_terms
    with ql_date(asof):
        schedule = ql.Schedule(ql.Date.from_date(terms.start), ql.Date.from_date(terms.end),
            ql.Period("6M"), ql.TARGET(), ql.Following, ql.Following, ql.DateGeneration.Forward, False)
        rights = ql.CallabilitySchedule()
        for event in contract.exercises:
            rights.append(ql.Callability(ql.BondPrice(event.price_per100, ql.BondPrice.Clean),
                ql.Callability.Call if event.exercise_type == "Call" else ql.Callability.Put,
                ql.Date.from_date(event.exercise_date)))
        instrument = ql.CallableFixedRateBond(bond.settlement_days, bond.face_amount,
            schedule, [terms.fixed_rate], ql.ActualActual(ql.ActualActual.ISDA), ql.Following,
            bond.redemption_per100, ql.Date.from_date(bond.issue_date), rights)
        handle = _ql_curve(curve, spread)
        if isinstance(model, HullWhiteCallableModel):
            tree = ql.HullWhite(handle, model.mean_reversion, model.volatility)
        else:
            tree = ql.G2(handle, model.mean_reversion_a, model.volatility_a,
                        model.mean_reversion_b, model.volatility_b, model.correlation)
        instrument.setPricingEngine(ql.TreeCallableFixedRateBondEngine(tree, model.time_steps))
        return bond.holdings * float(instrument.NPV())


def _independent_oracles(prepared, levels, *, exact_source=False):
    plan = prepared.plan
    products = plan.product_market
    asof = plan.context.asof
    curves = {c.curve_id: c if exact_source else _shifted_curve(c, levels) for c in plan.market_inputs.curves}
    result = {}
    for trade in plan.portfolio.trades:
        if trade.trade_id in {"long-callable", "short-puttable"}:
            model = products.callable_model_for(trade)
            spread = _value(levels, "CREDIT_SPREAD", trade.security_id, spread_type="security_discount")
            if isinstance(model, HullWhiteCallableModel):
                model = replace(model, volatility=_value(levels, "VOLATILITY", trade.security_id, parameter="volatility"))
            else:
                model = replace(model, volatility_a=_value(levels, "VOLATILITY", trade.security_id, parameter="volatility_a"),
                                volatility_b=_value(levels, "VOLATILITY", trade.security_id, parameter="volatility_b"))
            local = _ql_callable(trade, model, curves[trade.bond.reference_curve_id], spread, asof)
            result[trade.trade_id] = local
        elif trade.trade_id in {"long-convertible", "short-convertible"}:
            selected = products.equity_for(trade)
            config = products.convertible_for(trade)
            point = selected.volatility_by_quote_id(config.volatility_quote_id)
            equity = replace(selected.spot, value=_value(levels, "EQUITY_SPOT", trade.underlying_id))
            point = replace(point, volatility=_value(levels, "EQUITY_VOLATILITY", trade.underlying_id))
            issuer = replace(config.issuer_spread, spread=_value(levels, "CREDIT_SPREAD", trade.security_id,
                                                                 spread_type="issuer"))
            market = ConvertibleBondMarket(configuration_id="separate oracle", spot=equity,
                discount_curve=curves["gbp-riskfree"], equity_risk_free_curve=curves["gbp-riskfree"],
                dividend_curve=curves["gbp-dividend"], volatility=point, issuer_spread=issuer,
                provenance="fresh independently constructed QuantLib oracle")
            npv_per100 = _ql_reference(trade, market, config.time_steps)[0]
            result[trade.trade_id] = npv_per100 * trade.bond.face_amount * trade.bond.holdings / 100.
        else:
            spot = _value(levels, "EQUITY_SPOT", trade.underlying_id)
            vol = _value(levels, "EQUITY_VOLATILITY", trade.underlying_id)
            d, q = (_ql_curve(curves[key]).discount(ql.Date.from_date(trade.expiry))
                    for key in ("gbp-riskfree", "gbp-dividend"))
            time = (trade.expiry - asof).days / 365.
            value = ql.blackFormula(ql.Option.Put, trade.strike, spot*q/d, vol*sqrt(time), d)
            result[trade.trade_id] = value * trade.quantity * trade.position
    local_fx = 1 / _value(levels, "FX_SPOT", "GBP/EUR")
    reporting = {trade.trade_id: result[trade.trade_id] * (local_fx if trade.currency == "EUR" else 1.)
                 for trade in plan.portfolio.trades}
    return result, reporting


def _assert_oracle(prepared, levels, *, exact_source=False):
    value = prepared.plan.evaluate_trades(levels)
    local, report = _independent_oracles(prepared, levels, exact_source=exact_source)
    assert tuple(row.trade_id for row in value.trades) == prepared.plan.trade_ids
    for row in value.trades:
        assert row.local_npv == pytest.approx(local[row.trade_id], abs=1e-7, rel=1e-12)
        assert row.reporting_npv == pytest.approx(report[row.trade_id], abs=1e-7, rel=1e-12)
    assert value.valuation.npv == pytest.approx(fsum(report.values()), abs=1e-7, rel=1e-12)
    assert value.fidelity_id == prepared.plan.fidelity_id
    return value


@pytest.mark.parametrize("fine", [False, True])
def test_five_positions_two_currencies_base_and_severe_scenarios_match_fresh_ql(fine):
    prepared, domain, cases = EXAMPLE["build"](fine=fine)
    plan = prepared.plan
    assert plan.portfolio_identity == prepared.market.portfolio_identity
    assert len(plan.trade_ids) == 5
    assert len([k for k in plan.factor_keys if k.kind == "EQUITY_VOLATILITY"]) == 1
    assert len([k for k in plan.factor_keys if k.qualifier == "gbp-riskfree"]) == 1
    assert len([k for k in plan.factor_keys if k.qualifier == "eur-reference"]) == 3
    assert len([k for k in plan.factor_keys if k.kind == "VOLATILITY"]) == 3
    base = _assert_oracle(prepared, domain.base_values, exact_source=True)
    for currency in ("EUR", "GBP"):
        trades = tuple(t for t in plan.portfolio.trades if t.currency == currency)
        native = run(AnalyticsRequest(context=ValuationContext(plan.context.asof,currency),
            portfolio=Portfolio(trades), market=plan.market_inputs,
            market_configuration=plan.market_configuration, product_market=plan.product_market,
            analytics=AnalyticsSelection(pricing=True,cashflows=False))).pricing
        assert {t.trade_id: t.local_npv for t in base.trades if t.currency == currency} == dict(native.npvs)
    zero = (0.,) * len(domain.factor_keys)
    assert plan.evaluate_trades(domain.scenario_values(zero)) == base
    res = search_nonlinear_stress_candidates(domain, prepared=prepared, candidates=cases)
    assert res.selected_candidate_id == cases[0].candidate_id
    assert res.exact_valuation_count == 3 and not res.global_optimum_proven
    for item in res.evaluations:
        value = _assert_oracle(prepared, item.physical_values)
        assert value.valuation == item.valuation
        assert item.loss == base.valuation.npv - value.valuation.npv
    assert res.selected.loss > 100_000
    reverse = search_nonlinear_stress_candidates(domain, prepared=prepared, candidates=cases,
        objective=StressObjective(kind="reverse_min_severity", loss_target=50_000.))
    assert reverse.target_reached is True and reverse.selected_candidate_id == cases[0].candidate_id


def test_fixed_fidelity_is_not_calibration_and_fine_price_gap_is_explicit():
    coarse, coarse_domain, cases = EXAMPLE["build"]()
    fine, fine_domain, _ = EXAMPLE["build"](fine=True)
    assert coarse.plan.risk_axis == fine.plan.risk_axis
    assert coarse.plan.base_values == fine.plan.base_values
    assert coarse.plan.identity != fine.plan.identity
    assert coarse.plan.fidelity_id != fine.plan.fidelity_id
    case = cases[0]
    v1 = coarse.plan.evaluate_absolute(coarse_domain.scenario_values(case.coordinates)).npv
    v2 = fine.plan.evaluate_absolute(fine_domain.scenario_values(case.coordinates)).npv
    # Measured numerical fidelity rather than pretending exact tree prices
    # are independent of their discretization; the actual gap is reported.
    assert abs(v2 - v1) < 2_000.0
    with pytest.raises(ValueError, match="bind this exact"):
        search_nonlinear_stress_candidates(coarse_domain, prepared=fine, candidates=(case,))


def test_invalid_sources_model_levels_and_fx_fail_closed():
    source = EXAMPLE["inputs"]()
    prepared = prepare_nonlinear_stress_market(**source)
    wrong = replace(source["portfolio"].trades[0],
        bond=replace(source["portfolio"].trades[0].bond,holdings=2.))
    changed = dict(source, portfolio=Portfolio(trades=(wrong,*source["portfolio"].trades[1:])))
    other = prepare_nonlinear_stress_market(**changed)
    assert prepared.plan.trade_ids == other.plan.trade_ids
    with pytest.raises(ValueError, match="same source"):
        NonlinearStressMarket(market=prepared.market, plan=other.plan)
    with pytest.raises(TypeError, match="use prepare"):
        replace(prepared.plan, portfolio=changed["portfolio"])
    with pytest.raises(ValueError, match="foreign portfolio"):
        prepare_nonlinear_stress_market(**dict(source, spots=()))
    quote = source["spots"][0]
    reciprocal = FxSpotQuote(quote_currency=quote.base_currency,base_currency=quote.quote_currency,
        rate=1/quote.rate,provenance="reciprocal",asof=quote.asof)
    with pytest.raises(ValueError, match="reciprocal"):
        prepare_nonlinear_stress_market(**dict(source,spots=(quote,reciprocal)))
    market = source["market_inputs"]
    riskfree = next(c for c in market.curves if c.curve_id=="gbp-riskfree")
    nonflat = replace(riskfree,knots=(*riskfree.knots[:-1],(riskfree.knots[-1][0],.8)))
    with pytest.raises(UnsupportedAnalyticsError,match="explicitly flat"):
        prepare_nonlinear_stress_market(**dict(source, market_inputs=replace(market,curves=tuple(
            nonflat if c == riskfree else c for c in market.curves))))
    for key in prepared.plan.factor_keys:
        if key.kind in {"VOLATILITY","FX_SPOT","EQUITY_SPOT","EQUITY_VOLATILITY"}:
            with pytest.raises(ValueError):
                prepared.plan.evaluate_absolute(dict(prepared.market.base_values)|{key: -1.})
        elif key.kind=="CREDIT_SPREAD" and key.coordinate_value("spread_type")=="issuer":
            with pytest.raises(ValueError):
                prepared.plan.evaluate_absolute(dict(prepared.market.base_values)|{key: -1.})
    incomplete = dict(prepared.market.base_values)
    incomplete.popitem()
    with pytest.raises(ValueError,match="exact nonlinear stress axis"):
        prepared.plan.evaluate_absolute(incomplete)
    _, domain, cases = EXAMPLE["build"]()
    with pytest.raises(ValueError,match="authenticated"):
        search_stress_candidates(domain,candidates=cases,evaluate=prepared.plan.evaluate_absolute)
