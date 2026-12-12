from datetime import date
from math import fsum
from types import SimpleNamespace

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.exposure_swap_mark_run import store_native_swap_cube
from ingot.adapters.report_inputs.exposure_ccs_xva_source import (
    build_selected_ccs_credit, default_increments,
)
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole, ResolvedObjectMapping
from ingot.exposure.closeout import DefaultProbabilityIncrements
from ingot.exposure.kernels import (
    DeflatedExposureProfiles, DiscountedMarkCube, NumerairePaths, TradeMarkCube,
    CreditInputs, NettingAssignments, aggregate_exposures, compute_cva_dva, deflate_marks,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.reports.exposure import rows_from_deflated_profile


def _identity(dates):
    return ScenarioIdentity("ccs-test", "EUR", "EUR", "LGM", dates[0],
                            "Actual/Actual (ISDA)", (0, 1))


def test_zero_mpor_closeout_reuses_one_time_deflated_net_cube():
    dates = (date(2020, 1, 1), date(2020, 7, 1), date(2021, 1, 1))
    identity = _identity(dates)
    raw = TradeMarkCube(
        ("A", "B"), dates,
        (
            ((100.0, 120.0, 50.0), (100.0, -50.0, -20.0)),
            ((-20.0, 30.0, 10.0), (-20.0, 25.0, -10.0)),
        ),
        "EUR", identity.day_counter, identity.path_ids, identity,
    )
    numeraires = NumerairePaths(
        dates, ((1.0, 1.25, 1.5), (1.0, 0.8, 0.5)),
        identity.day_counter, identity.path_ids, identity,
    )
    stored_values = tuple(
        tuple(tuple(value if day_index == 0 else float(np.float32(
            value / numeraires.values[path_index][day_index]))
                    for day_index, value in enumerate(path))
              for path_index, path in enumerate(trade))
        for trade in raw.marks
    )
    stored = DiscountedMarkCube(
        raw.trade_ids, raw.dates, stored_values, "EUR", identity.day_counter,
        identity.path_ids, identity,
    )
    cp = DefaultProbabilityIncrements(
        dates[1:], (0.1, 0.2), "CPTY_A", "counterparty", identity,
    )
    own = DefaultProbabilityIncrements(
        dates[1:], (0.05, 0.1), "BANK", "own", identity,
    )
    expected = tuple(
        tuple(sum(stored.values[t][path][index] for t in range(2)) for path in range(2))
        for index in (1, 2)
    )
    combined = aggregate_exposures(stored, NettingAssignments(raw.trade_ids, ("CPTY_A","CPTY_A")))
    credit = CreditInputs(dates, (1.,.9,.7), (1.,.95,.85), .4,.4, identity.day_counter,"source-credit")
    adjustment = compute_cva_dva(combined["CPTY_A"],credit)
    expected_cva = fsum(
        0.6 * fsum(max(value, 0.0) for value in row) / 2 * increment
        for row, increment in zip(expected, cp.increments, strict=True)
    )
    expected_dva = fsum(
        0.6 * fsum(max(-value, 0.0) for value in row) / 2 * increment
        for row, increment in zip(expected, own.increments, strict=True)
    )
    assert adjustment.cva == pytest.approx(expected_cva, abs=1e-12)
    assert adjustment.dva == pytest.approx(expected_dva, abs=1e-12)
    assert adjustment.cva == pytest.approx(5.999999914169312, abs=1e-12)
    assert adjustment.dva == pytest.approx(2.26875, abs=1e-12)


def test_native_exposure_cube_is_deflated_before_float32_storage_including_t0():
    dates = (date(2020, 1, 1), date(2020, 7, 1))
    identity = _identity(dates)
    raw = TradeMarkCube(
        ("A",), dates, (((10.123456789, 21.987654321),
                         (10.123456789, -31.87654321)),),
        "EUR", identity.day_counter, identity.path_ids, identity,
    )
    numeraires = NumerairePaths(dates, ((1.0, 1.25), (1.0, 0.8)),
                                identity.day_counter, identity.path_ids, identity)
    stored = store_native_swap_cube(deflate_marks(raw, numeraires))
    expected = np.asarray(raw.marks) / np.asarray(numeraires.values)
    np.testing.assert_array_equal(stored.values, expected.astype(np.float32))
    assert stored.values[0][0][0] != raw.marks[0][0][0]
    profile = aggregate_exposures(stored, NettingAssignments(("A",), ("N",)))["N"]
    assert profile.epe[1] == float(np.float32(21.987654321 / 1.25)) / 2
    assert profile.ene[1] == float(np.float32(31.87654321 / 0.8)) / 2


def test_credit_survival_is_sampled_on_calendar_dates_and_keeps_increment_axis():
    dates = (date(2020, 1, 1), date(2020, 7, 1), date(2021, 1, 1))
    identity = _identity(dates)
    result = default_increments(
        dates, (1.0, 0.99, 0.96), obligor="CPTY_A",
        role="counterparty", identity=identity,
    )
    assert result.dates == dates[1:]
    assert result.increments == pytest.approx((0.01, 0.03), abs=1e-15)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        default_increments(
            dates, (1.0, 1.01, 0.96), obligor="CPTY_A",
            role="counterparty", identity=identity,
        )


def test_exposure_report_basel_means_follow_pinned_ore_calendar_integration():
    dates = (date(2016, 2, 5), date(2016, 8, 5), date(2017, 2, 6))
    identity = _identity(dates)
    profile = DeflatedExposureProfiles(
        dates, (10.0, 20.0, 30.0), (2.0, 3.0, 4.0), (10.0, 25.0, 40.0),
        "EUR", identity.day_counter, identity.path_ids, identity,
    )
    discounts = (1.0, 0.98, 0.96)
    rows, basel = rows_from_deflated_profile(
        profile, discount_factors=discounts, discount_reference="Yield/EUR/EUR1D",
        contract_maturity=dates[-1], key="CPTY_A", netting=True,
        expected_collateral=(0.0, 0.0, 0.0),
    )
    assert rows[0].values["TimeWeightedBaselEPE"] == pytest.approx(10.0)
    assert rows[1].values["TimeWeightedBaselEPE"] == pytest.approx(20.0 / 0.98)
    time_one = rows[1].time
    time_two = rows[2].time
    expected = ((20.0 / 0.98) * time_one + (30.0 / 0.96) * (time_two - time_one)) / time_two
    assert rows[2].values["TimeWeightedBaselEPE"] == pytest.approx(expected, abs=1e-12)
    assert basel == (rows[2].values["TimeWeightedBaselEPE"],
                     rows[2].values["TimeWeightedBaselEEPE"])


def test_selected_simulation_credit_does_not_fall_back_to_pricing_obligor():
    mapping = ResolvedObjectMapping("DefaultCurves", "pricing_credit",
                                    {"CP": "Default/USD/CP"}, {"CP": "pricing_credit"})
    pricing = ResolvedMarketRole("pricing", "pricing", "pricing",
                                 {"DefaultCurves": mapping})
    empty = ResolvedObjectMapping("DefaultCurves", "simulation_credit", {}, {})
    simulation = ResolvedMarketRole("simulation", "simulation", "simulation",
                                    {"DefaultCurves": empty})
    assembly = SimpleNamespace(roles={
        "pricing": SimpleNamespace(selector=pricing),
        "simulation": SimpleNamespace(selector=simulation),
    })
    with pytest.raises(UnsupportedInputError, match="simulation role is missing"):
        build_selected_ccs_credit(
            assembly, ("CP",), (date(2020, 1, 1),), market_role="simulation")
