"""Independent stored-coefficient replay; not native Ingot NPVMEM dispatch."""
import csv
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ingot.exposure import (CreditInputs, DiscountedMarkCube, NettingAssignments,
                            aggregate_exposures, compute_cva_dva)
from ingot.products.black_option import black_scalar_value
from ingot.scenario_identity import ScenarioIdentity

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pinned_npvmem_equity"
DATES = tuple(date.fromisoformat(d) for d in
              ("2023-06-05", "2023-07-05", "2023-08-07", "2023-09-05", "2023-10-05"))
T = np.array([(d-DATES[0]).days/365 for d in DATES])
IDS = tuple(range(1, 33))
DF_EXPIRY = .9905741875020625


def rows(name):
    with (FIXTURE / name).open() as f:
        return list(csv.DictReader(f))


def states(name):
    data = rows(name)
    assert len(data) == 129
    result = {}
    for k in range(1, 5):
        part = [r for r in data if int(r["step"]) == k]
        assert tuple(int(r["path"]) for r in part) == IDS
        np.testing.assert_allclose([float(r["time"]) for r in part], T[k], atol=1e-12, rtol=0)
        result[k] = np.array([(np.exp(float(r["equity_state"])), float(r["ir_state"])) for r in part])
    return result


def basis(z):
    s, x = z.T
    return np.column_stack((np.ones(len(z)), s, x, s*s, x*x, s*x))


def payoff(panel):
    spot, x = panel[3].T
    h = -np.expm1(-.03*T[3])/.03
    amounts = np.array([1000*black_scalar_value(s, 4350, 0, True) for s in spot])
    return amounts*DF_EXPIRY*np.exp(-h*x - .5*h*h*.01**2*T[3])


def replay(training, application):
    y = payoff(training)
    marks = np.zeros((32, len(DATES)))
    marks[:, 0] = payoff(application).mean()
    for k in (1, 2):
        fit, apply = training[k], application[k]
        mu, sigma = fit.mean(axis=0), fit.std(axis=0)
        coefficients, _, rank, _ = np.linalg.lstsq(basis((fit-mu)/sigma), y, rcond=None)
        assert rank == 6
        marks[:, k] = np.maximum(0, basis((apply-mu)/sigma) @ coefficients)
    return marks


@pytest.mark.parametrize("seed", [43, 113])
def test_pinned_training_marks_and_cva(seed):
    outer = states("outer-sobol-42.csv")
    train = states(f"train-mt-{seed}.csv")
    assert not (set(map(tuple, train[3])) & set(map(tuple, outer[3])))
    predicted = replay(train, outer)
    oracle = rows(f"ore-{seed}-rawcube.csv")
    assert len(oracle) == 129
    for k in range(5):
        part = [r for r in oracle if int(r["DateIndex"]) == k]
        assert tuple(int(r["Sample"]) for r in part) == (IDS if k else (0,))
        assert all(r["Date"] == DATES[k].isoformat() for r in part)
        expected = [float(r["Value"]) for r in part]
        actual = predicted[:, k] if k else predicted[:1, k]
        np.testing.assert_allclose(actual, expected, atol=(.02 if k < 3 else 0), rtol=0)

    identity = ScenarioIdentity("npvmem-outer-42", "EUR", "EUR", "risk-neutral",
                                DATES[0], "ACT/365F", IDS)
    cube = DiscountedMarkCube(("call",), DATES, predicted[None], "EUR", "ACT/365F", IDS, identity)
    profile = aggregate_exposures(cube, NettingAssignments(("call",), ("CPTY_A",)))["CPTY_A"]
    credit = CreditInputs(DATES, tuple(np.exp(-.02*T)), (1.,)*5, .4, .4, "ACT/365F", "synthetic")
    result = compute_cva_dva(profile, credit)
    net, = [r for r in rows(f"ore-{seed}-xva.csv") if not r["#TradeId"] and r["NettingSetId"] == "CPTY_A"]
    assert result.cva == pytest.approx(float(net["CVA"]), abs=.005, rel=0)
    assert result.dva == float(net["DVA"])
