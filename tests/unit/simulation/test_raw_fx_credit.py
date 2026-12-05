from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ingot.exposure import CreditInputs
from ingot.exposure.lifecycle_credit import BoundNettingCredit
from ingot.scenario_identity import ScenarioIdentity
from ingot.adapters.scenario_inputs.raw_fx_credit import bind_stochastic_fx_exposure_credit
from ingot.adapters.scenario_inputs.raw_stochastic_fx import price_raw_stochastic_gbpusd_forward
from ingot.simulation import LGMParams

SOURCE = Path(__file__).resolve().parents[3] / "tests/fixtures/gbp_usd_ois_bootstrap/Input/ore.xml"
ASOF = date(2016, 2, 5)


@pytest.fixture(scope="module")
def scenario():
    models = {ccy: LGMParams.constant(alpha, .03, model_reference_date=ASOF,
              model_day_counter="ACT/365F", provenance=f"manual-{ccy}")
              for ccy, alpha in (("GBP", .012), ("USD", .016))}
    return price_raw_stochastic_gbpusd_forward(
        SOURCE, trade_id="FX_GBP_USD_1Y",
        observation_dates=(date(2016, 8, 5), date(2017, 2, 9)),
        models=models, fx_volatility_assumption=.1,
        correlation_assumption=((1., .25, -.2), (.25, 1., .3), (-.2, .3, 1.)),
        path_count=2000, seed=231, run_id="fx-credit-test",
    )


def bound(scenario, *, source="synthetic_nodes", cp=None, own="BANK",
          cp_survival=(1, .95, .90, .8), own_survival=(1, .98, .96, .9),
          cp_recovery=.4, own_recovery=.3, identity=None):
    identity = identity or scenario.paths.identity
    credit = CreditInputs(scenario.values.dates, cp_survival, own_survival,
                          cp_recovery, own_recovery, identity.day_counter,
                          f"{source}:hand-credit")
    return BoundNettingCredit(scenario.trade.netting_set, "USD", identity,
                              cp or scenario.trade.counterparty, own, credit)


@pytest.mark.parametrize("source", ["synthetic_nodes", "raw_typed"])
def test_identity_preserving_single_deflation_and_credit(source, scenario):
    result = bind_stochastic_fx_exposure_credit(scenario, bound(scenario, source=source),
                                                credit_source_kind=source)
    assert result.raw_marks.identity == result.numeraires.identity == result.exposure.identity
    assert result.exposure.identity == scenario.paths.identity
    assert result.raw_marks.path_ids == scenario.paths.identity.path_ids
    assert result.credit_source_kind == source
    assert result.bound_credit.counterparty_obligor == scenario.trade.counterparty
    numeraires = np.asarray(result.numeraires.values).T
    np.testing.assert_allclose(numeraires, np.exp(scenario.paths.log_domestic_account),
                               rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(result.deflated_marks.values[0]).T,
                               scenario.values.marks / numeraires, rtol=1e-12, atol=1e-10)
    expected_gain = (scenario.values.deflated_marks
                     + np.cumsum(scenario.values.deflated_cashflows, axis=0))
    np.testing.assert_array_equal(result.discounted_cumulative_gain, expected_gain)
    assert result.adjustment.cva >= 0 and result.adjustment.dva >= 0
    assert result.exposure.epe[-1] == result.exposure.ene[-1] == 0


def test_zero_credit_full_recovery_and_binding_rejections(scenario):
    zero = bind_stochastic_fx_exposure_credit(
        scenario, bound(scenario, cp_survival=(1, 1, 1, 1),
                        own_survival=(1, 1, 1, 1)), credit_source_kind="synthetic_nodes")
    full = bind_stochastic_fx_exposure_credit(
        scenario, bound(scenario, cp_recovery=1, own_recovery=1),
        credit_source_kind="synthetic_nodes")
    assert zero.adjustment.cva == zero.adjustment.dva == 0
    assert full.adjustment.cva == full.adjustment.dva == 0
    with pytest.raises(ValueError, match="obligor"):
        bind_stochastic_fx_exposure_credit(
            scenario, bound(scenario, cp="OTHER"), credit_source_kind="synthetic_nodes")
    with pytest.raises(ValueError, match="source kind"):
        bind_stochastic_fx_exposure_credit(
            scenario, bound(scenario), credit_source_kind="raw_typed")
    wrong = replace(scenario.paths.identity, run_id="other-run")
    with pytest.raises(ValueError, match="identity"):
        bind_stochastic_fx_exposure_credit(
            scenario, bound(scenario, identity=wrong), credit_source_kind="synthetic_nodes")
    wrong_dates = CreditInputs((ASOF, date(2016, 8, 5)), (1, .9), (1, .9),
                               .4, .3, "ACT/365F", "synthetic_nodes:wrong-dates")
    mismatched = replace(bound(scenario), credit=wrong_dates)
    with pytest.raises(ValueError, match="survival dates"):
        bind_stochastic_fx_exposure_credit(scenario, mismatched,
                                           credit_source_kind="synthetic_nodes")
