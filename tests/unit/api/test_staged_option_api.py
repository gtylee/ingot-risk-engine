"""The staged public API routes supplied equity states through its option capability."""
from dataclasses import replace
from datetime import date, timedelta
from math import log

import numpy as np
import pytest

from ingot import (
    AnalyticsRequest, DatedCurve, EquityBlackVolatilityPoint, EquityLogSpotStates,
    EquityOptionContract, EquitySpotQuote, MarketConfiguration, MarketInputs,
    NativeEquityMarketSelection, NativeProductMarketInputs, Portfolio,
    ValuationContext, prepare, simulate, value, exposure, state_coordinate_delta, run,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.scenario_identity import ScenarioIdentity
from ingot.products.european_option_capability import (
    DatedEquityBlackOption, EQUITY_EUROPEAN_OPTION,
)


ASOF = date(2025, 1, 2)
EXPIRY = ASOF + timedelta(days=365)


def request():
    ccy, underlying = "GBP", "StagedEquity"
    discount = DatedCurve("GBP-risk-free", ccy,
        ((ASOF, 1.0), (EXPIRY, .95), (ASOF + timedelta(days=730), .90)), "ACT/365F")
    dividend = DatedCurve("GBP-dividend", ccy,
        ((ASOF, 1.0), (EXPIRY, .98), (ASOF + timedelta(days=730), .96)), "ACT/365F")
    spot = EquitySpotQuote("spot", underlying, ccy, ASOF, 100.0)
    vol = EquityBlackVolatilityPoint("vol", underlying, ccy, ASOF, EXPIRY, 100.0, .2, "ACT/365F")
    selection = NativeEquityMarketSelection("equity-config", spot, (vol,),
        discount.curve_id, dividend.curve_id, "staged test equity market")
    option = EquityOptionContract("euro-call", "cp", "equity-net", underlying,
        ccy, EXPIRY, "Call", 100.0, 2.0)
    return AnalyticsRequest(
        ValuationContext(ASOF, ccy), Portfolio((option,)),
        MarketInputs(ASOF, (discount, dividend), {}, "staged equity market"),
        MarketConfiguration("equity-config", {ccy: discount.curve_id}, {}),
        product_market=NativeProductMarketInputs(equities=(selection,)))


def test_public_staged_option_values_supplied_log_spots_and_analytic_delta():
    req = request()
    plan = prepare(request=req)
    ids = (11, 23, 47)
    states = EquityLogSpotStates(ASOF, np.log([90., 100., 110.]),
        ScenarioIdentity("equity-log-spot-input", "GBP", "GBP", "EQUITY_LOG_SPOT",
                         ASOF, "ACT/365F", ids))
    result = value(plan=plan, scenarios=states)
    assert result.identity.path_ids == ids
    assert result.base_npv == pytest.approx(run(req).pricing.npvs["euro-call"])
    assert result.marks[0] < result.marks[1] < result.marks[2]

    for index, path_id in enumerate(ids):
        analytic = state_coordinate_delta(plan=plan, scenarios=states,
            date=ASOF, path_id=path_id)["euro-call"]
        bump = 1e-5
        plus = np.array([states.log_spots[index] + bump])
        minus = np.array([states.log_spots[index] - bump])
        f_plus = EQUITY_EUROPEAN_OPTION.invoke("value_on_states",
            DatedEquityBlackOption(plan.contract, plan.market), plus)[0]
        f_minus = EQUITY_EUROPEAN_OPTION.invoke("value_on_states",
            DatedEquityBlackOption(plan.contract, plan.market), minus)[0]
        assert analytic == pytest.approx((f_plus - f_minus) / (2*bump), rel=3e-7)
    profiles = exposure(valuations=result)
    assert set(profiles.by_netting_set) == {"equity-net"}


def test_long_put_log_spot_delta_matches_downward_finite_difference():
    req = request()
    contract = EquityOptionContract("euro-put", "cp", "equity-net", "StagedEquity",
        "GBP", EXPIRY, "Put", 100.0, 2.0)
    plan = prepare(request=replace(req, portfolio=Portfolio((contract,))))
    log_spot = log(95.0)
    identity = ScenarioIdentity("put-delta", "GBP", "GBP", "EQUITY_LOG_SPOT",
                                ASOF, "ACT/365F", (7,))
    states = EquityLogSpotStates(ASOF, np.array([log_spot]), identity)
    analytic = state_coordinate_delta(plan=plan, scenarios=states,
        date=ASOF, path_id=7)["euro-put"]
    bump = 1e-5
    plus = value(plan=plan, scenarios=EquityLogSpotStates(
        ASOF, np.array([log_spot + bump]), identity)).marks[0]
    minus = value(plan=plan, scenarios=EquityLogSpotStates(
        ASOF, np.array([log_spot - bump]), identity)).marks[0]
    finite_difference = (plus - minus) / (2 * bump)
    assert analytic < 0.0
    assert analytic == pytest.approx(finite_difference, rel=3e-7)


@pytest.mark.parametrize("state_date,currency", [
    (ASOF + timedelta(days=1), "GBP"),
    (ASOF, "USD"),
])
def test_equity_state_delta_rejects_wrong_valuation_date_or_currency(state_date, currency):
    plan = prepare(request=request())
    identity = ScenarioIdentity("wrong-equity-delta", currency, currency,
        "EQUITY_LOG_SPOT", state_date, "ACT/365F", (7,))
    states = EquityLogSpotStates(state_date, np.array([log(100.0)]), identity)
    with pytest.raises(ValueError, match="selected option valuation date and currency"):
        state_coordinate_delta(plan=plan, scenarios=states,
            date=state_date, path_id=7)


def test_equity_states_require_identity_and_are_not_simulated_by_the_lgm_route():
    req = request()
    plan = prepare(request=req)
    with pytest.raises(UnsupportedAnalyticsError, match="caller supplied"):
        simulate(plan=plan)
    with pytest.raises(ValueError, match="scenario identity"):
        EquityLogSpotStates(ASOF, np.array([log(100.)]),
            ScenarioIdentity("different-clock", "GBP", "GBP", "LGM", ASOF,
                             "ACT/365F", (0,)))

