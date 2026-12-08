from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot.collateral.gap_types import PaidCashflowLedger
from ingot.exposure.kernels import (DiscountedMarkCube, NettingAssignments,
                                    NumerairePaths, TradeMarkCube)
from ingot.portfolio_cube import PortfolioValuationCube
from ingot.scenario_identity import ScenarioIdentity


ASOF = date(2026, 1, 5)
D1 = date(2027, 1, 5)
D2 = date(2028, 1, 5)
C1 = date(2027, 1, 12)
C2 = date(2028, 1, 12)


def sample():
    identity = ScenarioIdentity("portfolio-run", "EUR", "EUR", "EUR-bank-account",
                                ASOF, "ACT/365F", ("p0", "p1"))
    marks = TradeMarkCube(("A", "B"), (ASOF, D1, D2),
                          (((10, 11, 12), (10, 13, 14)),
                           ((-3, -4, -5), (-3, -6, -7))),
                          "EUR", "ACT/365F", identity.path_ids, identity)
    closeout = TradeMarkCube(("A", "B"), (ASOF, D1, D2),
                             (((0, 20, 30), (0, 22, 32)),
                              ((0, -8, -9), (0, -10, -11))),
                             "EUR", "ACT/365F", identity.path_ids, identity)
    ledger = PaidCashflowLedger("ledger-1", "NS", ("coupon", "fee"), (D1, D1),
                                ((2, 3), (-1, -4)), "EUR", identity.path_ids, identity)
    cube = PortfolioValuationCube(marks, NettingAssignments(("A", "B"), ("NS", "NS")),
                                  (15, -2), closeout, (C1, C2), (ledger,))
    return cube


def test_shape_identity_t0_overlay_depth_and_netting():
    cube = sample()
    assert cube.identity is cube.marks.identity
    assert cube.shape == (2, 2, 2, 2)
    assert cube.future_dates == (D1, D2)
    assert cube.t0("A", view="simulation") == 10
    assert cube.t0("A", view="ordinary") == 15
    assert cube.value("A", "p0", D1) == 11
    assert cube.value("A", "p0", D1, depth="closeout") == 20
    assert cube.netted_values()["NS"] == ((7, 7), (7, 7))
    assert cube.netted_values(depth="closeout")["NS"] == ((12, 21), (12, 21))
    assert cube.paid_flows("NS", D1, "p0") == 1
    assert cube.paid_flows("NS", D1, "p1") == -1
    assert cube.paid_flows("NS", D2, "p0") == 0
    batches = list(cube.iter_path_batches(1))
    assert [ids for ids, _ in batches] == [("p0",), ("p1",)]
    np.testing.assert_array_equal(batches[0][1][0], ((10, 11, 12),))
    np.testing.assert_array_equal(batches[1][1][0], ((10, 13, 14),))


def test_one_time_deflation_uses_existing_types_and_exact_identity():
    cube = sample()
    numeraires = NumerairePaths((ASOF, D1, D2), ((1, 2, 4), (1, 5, 10)),
                                "ACT/365F", cube.identity.path_ids, cube.identity)
    discounted = cube.deflated(numeraires, view="ordinary_overlay")
    assert isinstance(discounted, DiscountedMarkCube)
    np.testing.assert_array_equal(discounted.values[0][0], (15, 10.5, 8))
    assert discounted.values[0][1] == pytest.approx((15, 7.6, 6.4))
    netted = cube.netted_deflated_values(numeraires, view="ordinary_overlay")["NS"]
    assert netted[0] == pytest.approx((9.5, 7.75))
    assert netted[1] == pytest.approx((7.4, 6.7))
    with pytest.raises(TypeError, match="raw TradeMarkCube"):
        PortfolioValuationCube(discounted, cube.assignments, cube.ordinary_t0)
    with pytest.raises(ValueError, match="identities must match"):
        cube.deflated(replace(numeraires, identity=replace(cube.identity, run_id="other")),
                      view="simulation")


def test_rejects_axis_duplicate_zero_path_units_and_closeout_mismatch():
    cube = sample()
    with pytest.raises(ValueError, match="path_ids must be non-empty"):
        replace(cube.identity, path_ids=())
    with pytest.raises(ValueError, match="path_ids must be non-empty"):
        replace(cube.identity, path_ids=("p0", "p0"))
    with pytest.raises(ValueError, match="exact trade axis"):
        replace(cube, assignments=NettingAssignments(("B", "A"), ("NS", "NS")))
    with pytest.raises(ValueError, match="path-independent"):
        bad = list(list(path) for path in cube.marks.marks[0])
        bad[1][0] = 9
        replace(cube, marks=replace(cube.marks,
                                    marks=(tuple(tuple(path) for path in bad), cube.marks.marks[1])))
    with pytest.raises(ValueError, match="closeout dates"):
        replace(cube, closeout_dates=(D1, D1))
    with pytest.raises(ValueError, match="ledger identity"):
        replace(cube, paid_ledgers=(replace(cube.paid_ledgers[0],
                                           identity=replace(cube.identity, run_id="other")),))
    with pytest.raises(ValueError, match="unique"):
        replace(cube, paid_ledgers=(cube.paid_ledgers[0], cube.paid_ledgers[0]))
    with pytest.raises(ValueError, match="payment IDs must be unique"):
        replace(cube, paid_ledgers=(cube.paid_ledgers[0],
                                    replace(cube.paid_ledgers[0], ledger_id="ledger-2")))
    with pytest.raises(ValueError, match="ordinary t0"):
        replace(cube, ordinary_t0=(float("nan"), -2))


def test_unsupported_views_and_report_claims_are_not_exposed():
    cube = sample()
    with pytest.raises(ValueError, match="unsupported cube depth"):
        cube.value("A", "p0", D1, depth="exercise")
    with pytest.raises(ValueError, match="deflated view"):
        cube.deflated(NumerairePaths((ASOF, D1, D2), ((1, 2, 4), (1, 5, 10)),
                                     "ACT/365F", cube.identity.path_ids, cube.identity),
                      view="deflated")
    with pytest.raises(ValueError, match="batch_size"):
        list(cube.iter_path_batches(0))
    assert not hasattr(cube, "to_ore_report")
