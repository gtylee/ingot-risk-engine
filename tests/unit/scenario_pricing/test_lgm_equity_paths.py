"""Pinned native pathway and bounded equity contract/lifecycle tests."""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from datetime import date, timedelta
import gzip
from hashlib import sha256
import json
from math import exp
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.curve_views import curve_fingerprint
from ingot.domain.equity_forward import EquityForwardContract
from ingot.domain.equity_option import EquityOptionContract
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_equity_paths import (
    EquityLgmPathMarket, EquityLgmPremium, price_lgm_equity_forward, price_lgm_equity_option,
)
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec, FxLgmFactor
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint


RECORDS = Path(__file__).resolve().parents[2] / "oracle_records/equity_mixed_xva"
ASOF = date(2025, 2, 4)
EXPIRY = date(2026, 2, 4)
PREMIUM_DAY = date(2025, 3, 4)
CCY = "USD"


@dataclass(frozen=True)
class _Curve:
    rate: float
    reference_date: date = ASOF
    day_counter: str = "ACT/365F"
    interpolation: str = "LogLinear"
    horizon: float = 5.
    provenance: str = "orthogonal static curve for wrapper path contract"
    extrapolation_policy: str = "error"

    def discount(self, time):
        return exp(-self.rate * float(time))

    def instantaneous_forward(self, time):
        return self.rate


def _market(dates, fx):
    """The fixture drives this test's FX coordinates only; no engine output fit."""
    times = tuple((day-ASOF).days/365. for day in dates)
    path_ids = tuple(range(fx.shape[1]))
    grid = SimulationGrid(dates, times, "ACT/365F")
    curves = {"EUR": _Curve(.025), "USD": _Curve(.032)}
    params = {code: LGMParams.constant(
        .012, .03, model_reference_date=ASOF, model_day_counter=grid.model_clock)
        for code in curves}
    spec = CrossAssetLgmSpec(
        "EUR", tuple(curves), tuple(params.items()), tuple(curves.items()),
        (FxLgmFactor("USD", "EUR", (), (.12,)),),
        ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), "LGM", grid.model_clock)
    states = {code: np.zeros(fx.shape) for code in curves}
    nums = {code: np.vstack([LGM1F(params[code]).numeraire(t, states[code][i], curve)
                             for i,t in enumerate(times)])
            for code,curve in curves.items()}
    identity = ScenarioIdentity("synthetic-test-market", "EUR", "EUR", "LGM",
                                ASOF, grid.model_clock, path_ids)
    paths = ScenarioPaths(
        states, {"USDEUR": fx}, nums, grid, path_ids, "EUR", "EUR", "LGM", identity,
        {code: parameter_fingerprint(par) for code,par in params.items()}, "test-spec",
        {code: curve_fingerprint(curve, dates, times) for code,curve in curves.items()},
        _grid_fingerprint(grid),
    )
    return LgmScenarioMarket(paths, spec, {code:LgmCurveBinding(code,code,curve)
                                           for code,curve in curves.items()}, {})


def _terms():
    forward = EquityForwardContract(
        trade_id="EQ-FWD", counterparty="CP-SYNTH", netting_set="NET-SYNTH",
        underlying_id="ACME", currency=CCY, maturity=EXPIRY, strike=106., quantity=75., position=-1)
    option = EquityOptionContract(
        trade_id="EQ-CALL", counterparty=forward.counterparty, netting_set=forward.netting_set,
        underlying_id=forward.underlying_id, currency=CCY, expiry=EXPIRY, option_type="Call",
        strike=104., quantity=100., position=1)
    premium = EquityLgmPremium(currency=CCY, pay_date=PREMIUM_DAY, amount=123.45)
    return forward, option, premium


def _restore_native_market(sign):
    source = RECORDS / sign
    manifest = json.loads((RECORDS/"manifest.json").read_text())
    for name in ("modelscenarios.csv.gz","rawcube.csv.gz","npv.csv"):
        assert sha256((source/name).read_bytes()).hexdigest() == manifest["record_sha256"][f"{sign}/{name}"]
    with gzip.open(source/"modelscenarios.csv.gz", "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    dates = (ASOF, *sorted({date.fromisoformat(row["#Date"]) for row in rows}))
    ids = tuple(sorted({int(row["Scenario"]) for row in rows}))
    ix = {d: i for i,d in enumerate(dates)}
    shape = (len(dates), len(ids))
    spot, fx, numeraire = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    spot[0], fx[0], numeraire[0] = 101.5, 1./1.107, 1.
    axes = tuple((ix[date.fromisoformat(row["#Date"])], int(row["Scenario"])-1) for row in rows)
    assert len(set(axes)) == (len(dates)-1)*len(ids)

    def node_cube(name):
        out = np.ones((*shape,6))
        for row,(i,j) in zip(rows,axes,strict=True):
            out[i,j,1:] = [float(row[f"{name}/{k}"]) for k in range(5)]
        return out

    for row,ij in zip(rows,axes,strict=True):
        spot[ij] = float(row["EquitySpot/ACME/0"])
        fx[ij] = float(row["FXSpot/USDEUR/0"])
        numeraire[ij] = float(row["Numeraire"])

    # This is the fixed *as-of* interpolation axis of native
    # ScenarioSimMarket. The state quotes were generated at rolling tenor
    # dates, but reconstructing a rolling interpolation axis is incorrect.
    q_asof=ql.Date.from_date(ASOF)
    pillars = np.array([0., *((q_asof+ql.Period(p)-q_asof)/365.
                             for p in ("1M","3M","6M","1Y","2Y"))])

    def discounts(nodes, *, initial_short, initial_long):
        logs = np.log(nodes)
        def value(today, maturity):
            t = (maturity-today).days/365.
            if today == ASOF:
                return exp(-t * (initial_short if maturity == PREMIUM_DAY else initial_long))
            return np.exp(np.array([np.interp(t,pillars,row) for row in logs[ix[today]]]))
        return value

    binding = EquityLgmPathMarket(
        market=_market(dates,fx), underlying_id="ACME", currency=CCY, equity_spot=spot,
        forecast_discount=discounts(node_cube("YieldCurve/EQ-CARRY-USD"),
                                    initial_short=.046,initial_long=.054),
        payment_discount=discounts(node_cube("DiscountCurve/USD"), initial_short=.027,initial_long=.032),
        dividend_discount=lambda today, maturity:exp(-.017*(maturity-today).days/365.),
        volatility=.23,
    )
    return source,binding,numeraire


@pytest.mark.parametrize("sign", ("plus","minus"))
def test_pinned_native_equity_forward_and_option_marks_all_dates_and_paths(sign):
    source, market, numeraire = _restore_native_market(sign)
    forward, option, premium = _terms()
    marks = {forward.trade_id:price_lgm_equity_forward(forward,market),
             option.trade_id:price_lgm_equity_option(option,market,premium=premium)}
    without = price_lgm_equity_option(option,market)
    premium_at_t0 = premium.amount * market.payment_discount(ASOF,PREMIUM_DAY) / 1.107
    np.testing.assert_allclose(without[0]-marks[option.trade_id][0],premium_at_t0,rtol=0.,atol=1e-12)
    np.testing.assert_array_equal(without[1:],marks[option.trade_id][1:])
    assert all(np.count_nonzero(values[-1])==0 for values in marks.values())
    assert all(not values.flags.writeable for values in marks.values())
    with (source/"npv.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["#TradeId"] in marks:
                assert marks[row["#TradeId"]][0,0] == pytest.approx(float(row["NPV(Base)"]),abs=1.1e-6)
    # The oracle publishes depth-zero as once-deflated float32 and CSV
    # market states are rounded to eight decimals. No repricer uses the
    # raw cube or numeraire as an input to the price calculation.
    expected = {key:np.zeros_like(value) for key,value in marks.items()}
    seen = set()
    with gzip.open(source/"rawcube.csv.gz","rt",newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["#Id"]
            if key not in expected or row["Sample"]=="0":
                continue
            i,j = int(row["DateIndex"]),int(row["Sample"])-1
            assert row["Depth"]=="0"
            assert date.fromisoformat(row["Date"])==market.market.paths.grid.calendar_dates[i]
            assert (key,i,j) not in seen
            seen.add((key,i,j))
            expected[key][i,j]=float(row["Value"])
    assert len(seen)==2*(numeraire.shape[0]-1)*numeraire.shape[1]
    for key, values in marks.items():
        projected = (values[1:]/numeraire[1:]).astype(np.float32).astype(float)
        np.testing.assert_allclose(projected,expected[key][1:],rtol=0.,atol=.001)


def test_same_currency_premium_boundary_zero_vol_sign_and_disallow_unsupported_axes():
    d = (ASOF,PREMIUM_DAY,EXPIRY,EXPIRY+timedelta(days=1))
    fx = np.full((4,2),.9)
    selected = _market(d,fx)
    spots = np.array(((100.,100.),(120.,80.),(121.,81.),(122.,82.)))
    calls = []
    def pay(today, maturity):
        calls.append((today,maturity))
        return .98
    market = EquityLgmPathMarket(
        market=selected, underlying_id="ACME", currency=CCY, equity_spot=spots,
        forecast_discount=lambda t,T:.94, dividend_discount=lambda t,T:.99,
        payment_discount=pay, volatility=0.,
    )
    spots[1]=10.  # caller-owned data cannot mutate the bound spot state
    forward, option, premium = _terms()
    # Short put earns premium, with zero-vol intrinsic value on the forward.
    short_put=replace(option, option_type="Put", position=-1)
    marks=price_lgm_equity_option(short_put,market,premium=premium)
    expected_put=np.maximum(104.-np.array((120.,80.))*.99/.94,0.)
    np.testing.assert_allclose(marks[1],-.98*100.*expected_put*.9,rtol=0.,atol=1e-12)
    assert calls==[(ASOF,EXPIRY),(ASOF,PREMIUM_DAY),(PREMIUM_DAY,EXPIRY)]
    np.testing.assert_array_equal(marks[2:],0.)
    result=price_lgm_equity_forward(forward,market)
    np.testing.assert_allclose(result[1],-75.*(np.array((120.,80.))*.99/.94-106.)*.98*.9,
                               rtol=0.,atol=1e-12)
    np.testing.assert_array_equal(result[2:],0.)
    with pytest.raises(ValueError,match="underlying/currency"):
        price_lgm_equity_forward(replace(forward,underlying_id="other"),market)
    with pytest.raises(ValueError,match="future exact-grid"):
        price_lgm_equity_option(option,market,premium=replace(premium,currency="EUR"))
    with pytest.raises(ValueError,match="future exact-grid"):
        price_lgm_equity_option(option,market,premium=replace(premium,pay_date=PREMIUM_DAY+timedelta(days=1)))
    with pytest.raises(ValueError,match="static dividend"):
        price_lgm_equity_forward(forward,replace(market,dividend_discount=lambda t,T:np.ones(2)))
    with pytest.raises(ValueError,match="exact path axis"):
        price_lgm_equity_forward(forward,replace(market,payment_discount=lambda t,T:np.ones(3)))
    with pytest.raises(ValueError,match="common initial spot"):
        inconsistent = market.equity_spot.array.copy()
        inconsistent[0,1]=110.
        replace(market,equity_spot=inconsistent)
