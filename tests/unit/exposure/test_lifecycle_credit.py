from datetime import date

import pytest

from ingot.collateral.types import CollateralizedCloseoutPaths
from ingot.exposure.closeout import (DefaultProbabilityIncrements, deflate_closeout_paths)
from ingot.exposure.kernels import CreditInputs, NumerairePaths
from ingot.exposure.lifecycle_credit import BoundNettingCredit, integrate_bound_closeout_credit
from ingot.scenario_identity import ScenarioIdentity

D = lambda n: date(2025, 1, n)
IDENTITY = ScenarioIdentity("credit-run", "EUR", "EUR", "risk_neutral", D(1),
                            "ACT/365", (1, 2))


def raw():
    return CollateralizedCloseoutPaths((D(2), D(3)), (D(2), D(3)),
                                       ((10, -20), (30, -40)), ((0, 0), (0, 0)),
                                       "EUR", IDENTITY, "ns", "ledger", (), "policy", ((), ()))


def nums():
    return NumerairePaths((D(1), D(2), D(3)), ((1, 1, 1), (1, 1, 1)),
                          "ACT/365", IDENTITY.path_ids, IDENTITY)


def credit(cp=(1, .9, .6), own=(1, .8, .4), rc=.4, ro=.3):
    return CreditInputs((D(1), D(2), D(3)), cp, own, rc, ro, "ACT/365", "synthetic-credit")


def bound(**kwargs):
    return BoundNettingCredit(kwargs.get("netting_set", "ns"), kwargs.get("currency", "EUR"),
                              IDENTITY, kwargs.get("counterparty_obligor", "CP"),
                              kwargs.get("own_obligor", "OWN"), kwargs.get("credit", credit()))


def test_bound_credit_matches_two_path_two_default_hand_integral():
    result = integrate_bound_closeout_credit(raw(), nums(), bound())
    assert result.cva_by_default == pytest.approx((.3, 2.7), abs=1e-12, rel=0)
    assert result.dva_by_default == pytest.approx((1.4, 5.6), abs=1e-12, rel=0)
    assert result.cva == pytest.approx(3, abs=1e-12, rel=0)
    assert result.dva == pytest.approx(7, abs=1e-12, rel=0)
    assert result.netting_set == "ns" and result.gap_source_ledger_id == "ledger"
    assert result.credit_provenance == "synthetic-credit"


def test_zero_hazard_full_recovery_and_wrong_binding_reject():
    zero = integrate_bound_closeout_credit(raw(), nums(), bound(credit=credit((1, 1, 1), (1, 1, 1))))
    full = integrate_bound_closeout_credit(raw(), nums(), bound(credit=credit(rc=1, ro=1)))
    assert zero.cva == zero.dva == full.cva == full.dva == 0
    with pytest.raises(ValueError, match="distinct obligors"):
        bound(own_obligor="CP")
    with pytest.raises(ValueError, match="currency"):
        bound(currency="USD")
    with pytest.raises(ValueError, match="begin at one"):
        bound(credit=credit((.9, .8, .6), (1, .8, .4)))
    with pytest.raises(ValueError, match="netting set"):
        integrate_bound_closeout_credit(raw(), nums(), bound(netting_set="other"))
    wrong_dates = CreditInputs((D(1), D(2), D(4)), (1, .9, .6), (1, .8, .4), .4, .3,
                               "ACT/365", "synthetic-credit")
    with pytest.raises(ValueError, match="exactly match"):
        integrate_bound_closeout_credit(raw(), nums(), bound(credit=wrong_dates))
    cp = DefaultProbabilityIncrements((D(2), D(3)), (.1, .3), "CP", "counterparty", IDENTITY)
    own = DefaultProbabilityIncrements((D(2), D(3)), (.2, .4), "OWN", "own", IDENTITY)
    deflated = deflate_closeout_paths(raw(), nums(), cp, own)
    with pytest.raises(TypeError, match="raw closeout"):
        integrate_bound_closeout_credit(deflated, nums(), bound())
