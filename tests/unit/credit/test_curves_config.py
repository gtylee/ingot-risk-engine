from datetime import date, timedelta
from math import log

import pytest

from ingot.collateral.types import CollateralizedCloseoutPaths
from ingot.credit import (HazardRateNodes, SurvivalProbabilityNodes, NettingCreditConfig,
                          bound_credit_from_config, integrate_configured_closeout_credit)
from ingot.exposure.kernels import NumerairePaths
from ingot.scenario_identity import ScenarioIdentity

T0 = date(2025, 1, 1)
T1 = T0 + timedelta(days=365)
T2 = T1 + timedelta(days=365)
MID = T0 + timedelta(days=182)
IDENTITY = ScenarioIdentity("credit-nodes", "EUR", "EUR", "risk_neutral", T0,
                            "ACT/365", ("a", "b"))


def hazard(obligor="CP", rate=log(2), extrapolation="error"):
    return HazardRateNodes(obligor, T0, "ACT/365", (T0, T1, T2),
                           (rate, rate, rate), extrapolation, "manual-hazard")


def survival(obligor="OWN"):
    return SurvivalProbabilityNodes(obligor, T0, "ACT/365", (T0, T1, T2),
                                    (1, .8, .6), "error", "manual-survival")


def config(**changes):
    args = dict(netting_set="ns", currency="EUR", identity=IDENTITY,
                counterparty_obligor="CP", own_obligor="OWN",
                counterparty_curve=hazard(), own_curve=survival(),
                counterparty_recovery=.4, own_recovery=.25, provenance="hand")
    args.update(changes)
    return NettingCreditConfig(**args)


def raw():
    return CollateralizedCloseoutPaths((T1, T2), (T1, T2),
                                       ((10, -20), (30, -40)), ((0, 0), (0, 0)),
                                       "EUR", IDENTITY, "ns", "paid-ledger", (), "unit", ((), ()))


def nums():
    return NumerairePaths((T0, T1, T2), ((1, 2, 4), (1, 2, 4)),
                          "ACT/365", IDENTITY.path_ids, IDENTITY)


def test_hazard_and_survival_nodes_exact_dates_and_interpolation():
    h = hazard()
    assert h.survival(T0) == 1
    assert h.survival(T1) == pytest.approx(.5, abs=1e-12, rel=0)
    assert h.survival(T2) == pytest.approx(.25, abs=1e-12, rel=0)
    assert survival().survival(MID) == pytest.approx(.8 ** (182 / 365), abs=1e-12, rel=0)
    assert hazard(extrapolation="flat_hazard").survival(T2 + timedelta(days=365)) == pytest.approx(.125, abs=1e-12, rel=0)
    with pytest.raises(ValueError, match="horizon"):
        h.survival(T2 + timedelta(days=1))
    with pytest.raises(ValueError, match="horizon"):
        survival().survival(T2 + timedelta(days=1))


def test_curve_policy_and_shape_fail_closed():
    with pytest.raises(ValueError, match="nonnegative"):
        hazard(rate=-.01)
    with pytest.raises(ValueError, match="survival nodes"):
        SurvivalProbabilityNodes("CP", T0, "ACT/365", (T0, T1), (1, 1.01), "error", "bad")
    with pytest.raises(ValueError, match="strictly"):
        HazardRateNodes("CP", T0, "ACT/365", (T0, T0), (0, 0), "error", "bad")
    with pytest.raises(ValueError, match="only ACT/365F and ACT/360"):
        HazardRateNodes("CP", T0, "30/360(US)", (T0, T1), (0, 0), "error", "bad")
    with pytest.raises(ValueError, match="unsupported"):
        HazardRateNodes("CP", T0, "ACT/365", (T0, T1), (0, 0), "linear", "bad")
    with pytest.raises(ValueError, match="unsupported"):
        SurvivalProbabilityNodes("CP", T0, "ACT/365", (T0, T1), (1, .9), "flat", "bad")


def test_bound_config_default_increments_and_single_closeout_deflation():
    bound = bound_credit_from_config(config(), (T1, T2))
    assert bound.credit.counterparty_survival == pytest.approx((1, .5, .25), abs=1e-12, rel=0)
    result = integrate_configured_closeout_credit(raw(), nums(), config())
    # Means of positive exposures: 5 and 15. Default drops: .5 and .25.
    # N(tau): 2 and 4, so CVA = .6 * (5*.5/2 + 15*.25/4).
    assert result.cva == pytest.approx(.6 * (5 * .5 / 2 + 15 * .25 / 4), abs=1e-12, rel=0)
    # Means of negative magnitudes: 10 and 20. Own drops: .2 and .2.
    assert result.dva == pytest.approx(.75 * (10 * .2 / 2 + 20 * .2 / 4), abs=1e-12, rel=0)
    assert "manual-hazard" in result.credit_provenance


def test_zero_hazard_full_recovery_and_binding_rejections():
    zero_cp = hazard(rate=0)
    zero_own = HazardRateNodes("OWN", T0, "ACT/365", (T0, T2), (0, 0),
                               "error", "zero")
    result = integrate_configured_closeout_credit(raw(), nums(),
        config(counterparty_curve=zero_cp, own_curve=zero_own))
    assert result.cva == result.dva == 0
    full = integrate_configured_closeout_credit(raw(), nums(),
        config(counterparty_recovery=1, own_recovery=1))
    assert full.cva == full.dva == 0
    with pytest.raises(ValueError, match="obligor"):
        config(counterparty_curve=hazard("OTHER"))
    with pytest.raises(ValueError, match="currency"):
        config(currency="USD")
    with pytest.raises(ValueError, match="synthetic"):
        config(source_kind="raw_cds")
    with pytest.raises(ValueError, match="strictly"):
        bound_credit_from_config(config(), (T2, T1))
    with pytest.raises(ValueError, match="netting set"):
        integrate_configured_closeout_credit(raw(), nums(), config(netting_set="other"))


def test_credit_day_count_is_independent_of_scenario_model_clock():
    model_360 = ScenarioIdentity("credit-nodes", "EUR", "EUR", "risk_neutral", T0,
                                 "ACT/360", ("a", "b"))
    cfg = config(identity=model_360)
    bound = bound_credit_from_config(cfg, (T1, T2))
    assert model_360.day_counter == "ACT/360"
    assert bound.credit.clock_id == "ACT/365F"
    assert bound.credit.counterparty_survival[1] == pytest.approx(.5, abs=1e-12, rel=0)
    raw_360 = CollateralizedCloseoutPaths((T1, T2), (T1, T2),
        ((10, -20), (30, -40)), ((0, 0), (0, 0)), "EUR", model_360, "ns",
        "paid-ledger", (), "unit", ((), ()))
    nums_360 = NumerairePaths((T0, T1, T2), ((1, 2, 4), (1, 2, 4)),
                              "ACT/360", model_360.path_ids, model_360)
    assert integrate_configured_closeout_credit(raw_360, nums_360, cfg).cva == pytest.approx(
        .6 * (5 * .5 / 2 + 15 * .25 / 4), abs=1e-12, rel=0)
