from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ingot.scenario_pricing.domestic_fx import price_domestic_fx_forward
from ingot.adapters.scenario_inputs.raw_stochastic_fx import price_raw_stochastic_gbpusd_forward
from ingot.simulation import LGMParams
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT

SOURCE = Path(__file__).resolve().parents[3] / "tests/fixtures/gbp_usd_ois_bootstrap/Input/ore.xml"
ASOF = date(2016, 2, 5)
MID, AFTER = date(2016, 8, 5), date(2017, 2, 9)
CORRELATION = ((1., .25, -.2), (.25, 1., .3), (-.2, .3, 1.))


def models():
    return {currency: LGMParams.constant(alpha, .03, model_reference_date=ASOF,
              model_day_counter="ACT/365F", provenance=f"manual-{currency}-raw-fx")
            for currency, alpha in (("GBP", .012), ("USD", .016))}


def run(**changes):
    args = dict(trade_id="FX_GBP_USD_1Y", observation_dates=(MID, AFTER),
                models=models(), fx_volatility_assumption=.1,
                correlation_assumption=CORRELATION, path_count=20_000,
                seed=231, run_id="stochastic-raw-gbpusd")
    args.update(changes)
    return price_raw_stochastic_gbpusd_forward(SOURCE, **args)


def test_raw_stochastic_rate_fx_gain_settlement_and_provenance():
    result = run()
    assert result.paths.identity.measure == DOMESTIC_BANK_ACCOUNT
    assert result.paths.identity.base_currency == "USD"
    assert result.paths.identity.measure_currency == "USD"
    assert result.paths.foreign_currency == "GBP"
    assert result.values.identity == result.paths.identity
    assert result.values.settlement_date == result.evaluated.maturity == date(2017, 2, 8)
    assert result.values.settlement_date != result.trade.maturity
    assert result.spot_quote_ids == ("FX/RATE/GBP/USD",)
    assert {("EUR","GBP"),("EUR","USD")} <= result.snapshot.fx_spots.keys()
    assert result.fx_volatility_assumption == .1
    assert result.correlation_assumption == CORRELATION
    assert result.paths.rate_domestic[-1].std() > 0
    assert result.paths.rate_foreign[-1].std() > 0
    dates = result.values.dates
    ix = dates.index(result.values.settlement_date)
    spot = result.paths.fx_spot
    t = result.paths.grid.model_times[ix]
    expected_t0 = (result.trade.bought_amount * spot[0, 0] * result.curves["GBP"].discount(t)
                   - result.trade.sold_amount * result.curves["USD"].discount(t))
    np.testing.assert_allclose(result.values.marks[0], expected_t0, rtol=1e-12, atol=1e-8)
    assert np.all(result.values.marks[ix:] == 0)
    assert np.count_nonzero(result.values.paid_cashflows[:ix]) == 0
    assert np.count_nonzero(result.values.paid_cashflows[ix + 1:]) == 0
    np.testing.assert_allclose(result.values.paid_cashflows[ix],
                               result.trade.bought_amount * spot[ix] - result.trade.sold_amount,
                               rtol=1e-12, atol=1e-8)
    gains = result.values.deflated_marks + np.cumsum(result.values.deflated_cashflows, axis=0)
    for row in gains:
        se = row.std(ddof=1) / np.sqrt(row.size)
        assert abs(row.mean() - result.npv_t0_usd) <= 5 * se + 1e-8


def test_wrong_model_clock_currency_and_source_fingerprint_reject():
    wrong_clock = models()
    wrong_clock["GBP"] = LGMParams.constant(.012, .03, model_reference_date=ASOF,
                                            model_day_counter="ACT/360", provenance="manual-wrong")
    with pytest.raises(ValueError, match="clocks"):
        run(models=wrong_clock, path_count=8)
    with pytest.raises(ValueError, match="GBP and USD"):
        run(models={"EUR": models()["GBP"], "USD": models()["USD"]}, path_count=8)
    with pytest.raises(ValueError, match="stochastic volatility"):
        run(models={"GBP": LGMParams.constant(0, .03, model_reference_date=ASOF,
            model_day_counter="ACT/365F"), "USD": models()["USD"]}, path_count=8)
    with pytest.raises(ValueError, match="volatility"):
        run(fx_volatility_assumption=-.1, path_count=8)
    result = run(path_count=8)
    changed = dict(result.models)
    changed["GBP"] = LGMParams.constant(.02, .03, model_reference_date=ASOF,
                                         model_day_counter="ACT/365F", provenance="manual-other")
    with pytest.raises(ValueError, match="source model or curve"):
        price_domestic_fx_forward(result.trade, result.evaluated, result.paths,
                                  changed, result.curves)
    wrong_curves = dict(result.curves)
    wrong_curves["GBP"] = result.curves["USD"]
    with pytest.raises(ValueError, match="source model or curve"):
        price_domestic_fx_forward(result.trade, result.evaluated, result.paths,
                                  result.models, wrong_curves)
    with pytest.raises(ValueError, match="models, and curves"):
        price_domestic_fx_forward(result.trade, result.evaluated, result.paths,
                                  result.models, {"USD": result.curves["USD"]})
