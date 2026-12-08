from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.raw_fx import price_raw_gbpusd_forward_scenarios
from ingot.scenario_pricing.fx import path_fx_rate, price_fx_forward_paths

SOURCE = Path(__file__).resolve().parents[3] / "tests/fixtures/gbp_usd_ois_bootstrap/Input/ore.xml"
MID = date(2016, 8, 5)
AFTER = date(2017, 2, 9)


def run(**changes):
    args = dict(trade_id="FX_GBP_USD_1Y", observation_dates=(MID, AFTER),
                path_count=20_000, seed=231, run_id="raw-gbpusd-231",
                fx_volatility_assumption=.10)
    args.update(changes)
    return price_raw_gbpusd_forward_scenarios(SOURCE, **args)


def test_raw_market_forward_carry_signed_payment_and_gain_martingale():
    result = run()
    dates = result.values.dates
    settlement = result.evaluated.maturity
    assert result.values.settlement_date == settlement == date(2017, 2, 8)
    assert settlement != result.trade.maturity
    assert result.spot_quote_ids == ("FX/RATE/GBP/USD",)
    assert all(result.snapshot.quote_values[q] > 0 for q in result.spot_quote_ids)
    # Reporting quotes remain source-bound, but are not the traded spot.
    assert {("EUR","GBP"),("EUR","USD")} <= result.snapshot.fx_spots.keys()
    assert set(result.curves) == {"GBP", "USD"}
    assert result.fx_volatility_assumption == .10
    spot = result.market.fx_spots_asof[("GBP","USD")]
    assert result.evaluated.traded_fx_spot == spot
    t = result.paths.grid.model_times[dates.index(settlement)]
    expected_t0 = (result.trade.bought_amount * spot * result.curves["GBP"].discount(t)
                   - result.trade.sold_amount * result.curves["USD"].discount(t))
    np.testing.assert_allclose(result.values.values[0], expected_t0, rtol=1e-12, atol=1e-8)
    ix = dates.index(settlement)
    assert np.count_nonzero(result.values.paid_cashflows[:ix]) == 0
    assert np.count_nonzero(result.values.paid_cashflows[ix + 1:]) == 0
    assert np.count_nonzero(result.values.paid_cashflows[ix]) == 20_000
    assert np.all(result.values.values[ix:] == 0)
    np.testing.assert_array_equal(result.values.paid_cashflows[ix],
        result.trade.bought_amount * result.paths.fx_spots["GBP/USD"][ix]
        - result.trade.sold_amount)
    numeraire = result.paths.numeraires["USD"]
    gains = (result.values.values / numeraire
             + np.cumsum(result.values.paid_cashflows / numeraire, axis=0))
    for row in gains:
        se = row.std(ddof=1) / np.sqrt(row.size)
        assert abs(row.mean() - result.npv_t0_usd) <= 5 * se + 1e-8


def test_zero_volatility_is_deterministic_and_wrong_inputs_reject():
    result = run(path_count=7, fx_volatility_assumption=0)
    spot0 = result.paths.fx_spots["GBP/USD"][0, 0]
    assert result.values.identity.base_currency == "USD"
    assert result.values.identity.measure_currency == "USD"
    np.testing.assert_array_equal(path_fx_rate(result.paths, "GBP", "USD"),
                                  result.paths.fx_spots["GBP/USD"])
    np.testing.assert_array_equal(path_fx_rate(result.paths, "USD", "GBP"),
                                  1.0 / result.paths.fx_spots["GBP/USD"])
    with pytest.raises(ValueError, match="exactly the oriented currency pair"):
        price_fx_forward_paths(result.trade, result.evaluated, result.paths,
                               {"USD": result.curves["USD"]})
    for i, t in enumerate(result.paths.grid.model_times):
        expected = (spot0 * result.curves["GBP"].discount(t)
                    / result.curves["USD"].discount(t))
        np.testing.assert_allclose(result.paths.fx_spots["GBP/USD"][i], expected,
                                   rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="volatility"):
        run(fx_volatility_assumption=-.1)
    with pytest.raises(ValueError, match="observation_dates"):
        run(observation_dates=(MID, MID))
    with pytest.raises(ValueError, match="source-curve horizon"):
        run(observation_dates=(date(2040, 1, 1),), path_count=7)
    with pytest.raises(ValueError, match="selected trade"):
        run(trade_id="missing", path_count=7)

def test_raw_fx_model_prefers_independent_direct_cross_and_resolves_fallback(tmp_path):
    import shutil
    from xml.etree import ElementTree as ET

    ore = tmp_path/"Input/ore.xml"
    shutil.copytree(SOURCE.parent, ore.parent)
    quote_file = next(ore.parent.glob("market*.txt"))
    before = quote_file.read_text()
    assert before.count("20160205 FX/RATE/GBP/USD 1.40") == 1
    quote_file.write_text(before.replace("20160205 FX/RATE/GBP/USD 1.40",
                                       "20160205 FX/RATE/GBP/USD 1.42"))
    kwargs = dict(trade_id="FX_GBP_USD_1Y", observation_dates=(MID,AFTER),
                  path_count=2, seed=7, run_id="independent-source-cross",
                  fx_volatility_assumption=0)
    direct = price_raw_gbpusd_forward_scenarios(ore, **kwargs)
    assert direct.spot_quote_ids == ("FX/RATE/GBP/USD",)
    direct0 = direct.market.fx_spots_asof[("GBP","USD")]
    cross0 = direct.market.fx_spots_asof[("EUR","USD")]/direct.market.fx_spots_asof[("EUR","GBP")]
    assert direct0 != pytest.approx(cross0)
    assert direct.paths.fx_spots["GBP/USD"][0,0] == pytest.approx(direct0,abs=1e-14)
    role = ore.parent/"todaysmarket.xml"
    tree = ET.parse(role)
    spots = tree.find("./FxSpots")
    spots.remove(spots.find("./FxSpot[@pair='GBPUSD']"))
    tree.write(role)
    fallback = price_raw_gbpusd_forward_scenarios(ore, **kwargs)
    assert fallback.spot_quote_ids == ("FX/RATE/EUR/GBP","FX/RATE/EUR/USD")
    assert fallback.paths.fx_spots["GBP/USD"][0,0] == pytest.approx(cross0,abs=1e-14)
