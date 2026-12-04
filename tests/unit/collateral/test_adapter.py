from dataclasses import replace
from datetime import date

import pytest

from ingot.collateral import (
    CsaTerms, CloseoutSchedule, MarginEventSchedule,
    collateral_paths_from_raw_marks, collateralized_closeout_from_raw_marks,
)
from ingot.exposure import DiscountedMarkCube, NettingAssignments, TradeMarkCube
from ingot.scenario_identity import ScenarioIdentity

D = lambda n: date(2025, 1, n)
IDENTITY = ScenarioIdentity("run-1", "EUR", "EUR", "risk_neutral", D(1), "ACT/365", (101, 202))
DATES = (D(1), D(2), D(3))
SCHEDULE = MarginEventSchedule(DATES, (D(2),))
ASSIGNMENTS = NettingAssignments(("swap-a", "swap-b"), ("ns-a", "ns-b"))


def raw_marks(identity=IDENTITY):
    return TradeMarkCube(
        trade_ids=("swap-a", "swap-b"), dates=DATES,
        marks=(((0, 100, 110), (0, 80, 90)), ((0, 900, 910), (0, 800, 810))),
        currency=identity.base_currency, clock_id=identity.day_counter,
        path_ids=identity.path_ids, identity=identity,
    )


def test_raw_marks_adapter_aggregates_netting_set_and_preserves_identity():
    result = collateral_paths_from_raw_marks(raw_marks(), ASSIGNMENTS, "ns-a", SCHEDULE,
                                             CsaTerms(currency="EUR"), expected_identity=IDENTITY)
    assert result.target == ((0, 0), (100, 80), (110, 90))
    assert result.settled == ((0, 0), (100, 80), (100, 80))
    assert result.identity == IDENTITY


def test_raw_mark_closeout_requires_exact_identity_and_date_grid():
    closeout = CloseoutSchedule((D(2),), (D(3),), ((5, 7),))
    result = collateralized_closeout_from_raw_marks(
        raw_marks(), ASSIGNMENTS, "ns-a", SCHEDULE, closeout, CsaTerms(currency="EUR"),
        expected_identity=IDENTITY,
    )
    assert result.closeout_dates == (D(3),)
    assert result.identity == IDENTITY
    off_grid = CloseoutSchedule((D(2),), (date(2025, 1, 4),), ((0, 0),))
    with pytest.raises(ValueError, match="exact value grid"):
        collateralized_closeout_from_raw_marks(
            raw_marks(), ASSIGNMENTS, "ns-a", SCHEDULE, off_grid,
            CsaTerms(currency="EUR"), expected_identity=IDENTITY,
        )


@pytest.mark.parametrize("changed", [
    {"run_id": "run-2"},
    {"measure": "terminal_measure"},
    {"day_counter": "ACT/360"},
    {"path_ids": (202, 101)},
])
def test_rejects_scenario_run_measure_clock_and_path_order_mismatches(changed):
    bad = replace(IDENTITY, **changed)
    with pytest.raises(ValueError, match="expected scenario run, measure, clock and path identity"):
        collateral_paths_from_raw_marks(raw_marks(bad), ASSIGNMENTS, "ns-a", SCHEDULE,
                                        CsaTerms(currency="EUR"), expected_identity=IDENTITY)


def test_rejects_currency_mismatch_and_already_deflated_marks():
    with pytest.raises(ValueError, match="currencies must match"):
        collateral_paths_from_raw_marks(raw_marks(), ASSIGNMENTS, "ns-a", SCHEDULE,
                                        CsaTerms(currency="USD"), expected_identity=IDENTITY)
    raw = raw_marks()
    deflated = DiscountedMarkCube(raw.trade_ids, raw.dates, raw.marks, raw.currency,
                                  raw.clock_id, raw.path_ids, raw.identity)
    with pytest.raises(TypeError, match="raw TradeMarkCube"):
        collateral_paths_from_raw_marks(deflated, ASSIGNMENTS, "ns-a", SCHEDULE,
                                        CsaTerms(currency="EUR"), expected_identity=IDENTITY)


def test_rejects_measure_currency_mismatch_for_same_currency_collateral():
    foreign_measure = replace(IDENTITY, measure_currency="USD")
    with pytest.raises(ValueError, match="scenario measure currency"):
        collateral_paths_from_raw_marks(raw_marks(foreign_measure), ASSIGNMENTS, "ns-a", SCHEDULE,
                                        CsaTerms(currency="EUR"), expected_identity=foreign_measure)


def test_rejects_assignment_order_or_wrong_netting_set():
    swapped = NettingAssignments(("swap-b", "swap-a"), ("ns-b", "ns-a"))
    with pytest.raises(ValueError, match="trade order exactly"):
        collateral_paths_from_raw_marks(raw_marks(), swapped, "ns-a", SCHEDULE,
                                        CsaTerms(currency="EUR"), expected_identity=IDENTITY)
    with pytest.raises(ValueError, match="has no assigned raw marks"):
        collateral_paths_from_raw_marks(raw_marks(), ASSIGNMENTS, "missing", SCHEDULE,
                                        CsaTerms(currency="EUR"), expected_identity=IDENTITY)
