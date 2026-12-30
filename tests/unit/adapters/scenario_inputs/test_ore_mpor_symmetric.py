from dataclasses import replace
from datetime import date, timedelta

import pytest

from ingot.adapters.scenario_inputs.ore_mpor_symmetric import ore_symmetric_default_exposure
from ingot.collateral.ore_request_types import NettingSetTerms
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments
from ingot.scenario_identity import ScenarioIdentity


def _fixture(marks, offsets=(0, 2, 4), *, rates=None, maturity=None):
    asof = date(2025, 1, 1)
    dates = tuple(asof + timedelta(days=o) for o in offsets)
    identity = ScenarioIdentity("independent-ledger", "USD", "USD", "risk_neutral", asof,
                                "ACT/365F", (3, 5))
    cube = DiscountedMarkCube(("T",), dates, (marks,), "USD", "ACT/365F", identity.path_ids, identity)
    assignments = NettingAssignments(("T",), ("CP",))
    terms = NettingSetTerms("CP", "USD", "USD-SOFR", 0., 0., 0., 0., 0., "FIXED",
                            "1D", "1D", "2D", 2, 0., 0., ("USD",))
    ledger = PathwiseFixingLedger(
        "USD-SOFR", "USD", "ACT/360", "Yield/USD/SOFR", dates, dates, dates,
        tuple(d + timedelta(days=1) for d in dates), (1/360,) * len(dates),
        rates or ((0., 0.),) * len(dates), identity.path_ids, identity, "synthetic",
    )
    return cube, assignments, terms, ledger, maturity or dates[-1]


def test_legacy_symmetric_lags_collateral_not_exposure_and_keeps_terminal_event():
    cube, assignments, terms, ledger, maturity = _fixture(((100., 160., 200.), (100., 40., -50.)))
    result = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
                                           maturity=maturity, quantile=.95)
    # On day 1, next observed mark 160/40 leads to a call of +60/-60 due day 3.
    # Day 2 exposure is already stored in default-date coordinates: 160-100,
    # 40-100. Day 4 settles 160/40, retaining the final existing cube marks.
    assert result.default_dates == cube.dates[1:]
    assert result.settled_collateral == ((100., 100.), (160., 40.))
    assert result.stored_exposure == ((60., -60.), (40., -90.))
    assert result.profiles.epe == (100., 30., 20.)
    assert result.profiles.ene == (0., 30., 45.)
    assert result.profiles.pfe == (100., 60., 40.)
    assert result.expected_collateral == (100., 100., 100.)
    assert result.account_end == maturity + timedelta(days=2)


def test_native_account_closes_after_maturity_plus_lag_without_future_marks():
    cube, assignments, terms, ledger, _ = _fixture(
        ((100., 160., 0., 0., 0.), (100., 40., 0., 0., 0.)),
        offsets=(0, 2, 4, 6, 8), rates=((0., 0.),) * 3 + ((3.65, -1.825),) * 2,
    )
    result = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
                                           maturity=cube.dates[2], quantile=.95)
    # Account closes immediately after maturity+MPOR; any residual compounded
    # collateral cannot remain in the final observed exposure.
    assert result.account_end == cube.dates[3]
    assert result.settled_collateral[-1] == (0., 0.)
    assert result.stored_exposure[-1] == (0., 0.)
    assert result.default_dates[-1] == cube.dates[-1]

def test_zero_parity_for_all_default_cube_modes():
    cube, assignments, terms, ledger, maturity = _fixture(((100., 160., 200.), (100., 40., -50.)))
    terms = replace(terms, margin_period_days=0, margin_period_of_risk="0D")
    for mode in ("Symmetric", "AsymmetricCVA", "AsymmetricDVA"):
        result = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
            maturity=maturity, quantile=.95, calculation_type=mode)
        # Same-day call is recorded after the next event; the final event
        # has no following update when zero MPOR and maturity coincide.
        assert result.settled_collateral == ((160., 40.), (200., -50.))
        assert result.stored_exposure == ((0., 0.), (0., 0.))


def test_nolag_uses_default_marks_for_margin_and_paired_closeout_marks_for_exposure():
    cube, assignments, terms, ledger, maturity = _fixture(
        ((100., 160., 200.), (100., 40., -50.)))
    closeout = replace(cube, values=(((100., 300., 400.), (100., 20., 10.)),))
    result = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
        maturity=maturity, quantile=.95, calculation_type="NoLag", closeout_cube=closeout)
    assert result.settled_collateral == ((160., 40.), (200., -50.))
    assert result.stored_exposure == ((140., -20.), (200., 60.))
    assert result.profiles.epe == (100., 70., 130.)
    assert result.profiles.ene == (0., 10., 0.)
    assert result.profiles.pfe == (100., 140., 200.)
    assert result.calculation_type == "NoLag"


def test_directional_asymmetry_and_fixed_independent_amount():
    cube, assignments, terms, ledger, maturity = _fixture(((100., 160., 200.), (100., 40., -50.)))
    terms = replace(terms, independent_amount_held=10.)
    cva = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
        maturity=maturity, quantile=.95, calculation_type="AsymmetricCVA")
    dva = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
        maturity=maturity, quantile=.95, calculation_type="AsymmetricDVA")
    assert cva.settled_collateral == ((110., 50.), (170., -40.))
    assert dva.settled_collateral == ((170., 110.), (210., 50.))
    assert cva.stored_exposure == ((50., -10.), (30., -10.))
    assert dva.stored_exposure == ((-10., -70.), (-10., -100.))


def test_separate_call_and_post_schedules_and_native_next_account_date():
    cube, assignments, terms, ledger, maturity = _fixture(
        ((100., 160., 200.), (100., 40., -50.)))
    terms = replace(terms, call_frequency="2D", post_frequency="3D")
    result = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
        maturity=maturity, quantile=.95)
    assert result.settled_collateral == ((100., 100.), (160., 100.))

def test_negative_fixed_independent_amount_reduces_receivable_target():
    cube, assignments, terms, ledger, maturity = _fixture(((100., 160., 200.), (100., 40., -50.)))
    result = ore_symmetric_default_exposure(
        cube, assignments, replace(terms, independent_amount_held=-10.), ledger,
        maturity=maturity, quantile=.95, calculation_type="AsymmetricDVA")
    assert result.settled_collateral == ((150., 90.), (190., 30.))


def test_next_account_date_is_path_specific_between_non_daily_calls():
    cube, assignments, terms, ledger, maturity = _fixture(
        ((100., 110., 160., 200.), (100., 90., 40., -50.)),
        offsets=(0, 1, 4, 5),
    )
    terms = replace(terms, call_frequency="3D", post_frequency="4D")
    result = ore_symmetric_default_exposure(
        cube, assignments, terms, ledger, maturity=maturity, quantile=.95)
    # Path 0 has a receipt due on day 5; path 1 has no account update on
    # that date and uses the day-6 settled posting instead (native lower bound).
    assert result.settled_collateral == ((100., 100.), (100., 100.), (160., 40.))


@pytest.mark.parametrize(("mode", "message"), (("NoLag", "paired deflated closeout"),
                                                  ("Unknown", "unsupported stored-default-cube")))
def test_missing_closeout_or_unknown_mode_fails_closed(mode, message):
    cube, assignments, terms, ledger, maturity = _fixture(((100., 160., 200.), (100., 40., -50.)))
    with pytest.raises(UnsupportedInputError, match=message):
        ore_symmetric_default_exposure(
            cube, assignments, terms, ledger, maturity=maturity, quantile=.95,
            calculation_type=mode)


def test_exposure_dense_views_snapshot_legacy_inputs_without_boxing_or_mutability():
    import numpy as np
    from ingot.adapters.scenario_inputs.ore_mpor_symmetric import OreSymmetricDefaultExposure

    cube, assignments, terms, ledger, maturity = _fixture(((100., 160., 200.), (100., 40., -50.)))
    result = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
                                           maturity=maturity, quantile=.95)
    marks = np.array(result.stored_exposure)
    balances = np.array(result.settled_collateral)
    copy = OreSymmetricDefaultExposure(
        identity=result.identity, netting_set=result.netting_set,
        default_dates=result.default_dates, stored_exposure=marks,
        settled_collateral=balances, profiles=result.profiles,
        expected_collateral=result.expected_collateral, maturity=result.maturity,
        account_end=result.account_end, calculation_type=result.calculation_type,
        convention=result.convention)
    assert copy == result
    marks[:] = 0.
    balances[:] = 0.
    assert copy.stored_exposure == result.stored_exposure
    assert copy.settled_collateral == result.settled_collateral
    for view in (copy.stored_exposure_array, copy.settled_collateral_array):
        assert view.dtype == np.float64 and not view.flags.writeable
        with pytest.raises(ValueError):
            view.setflags(write=True)
    # Metadata changes are local to this fresh view, not the storage owner.
    view = copy.stored_exposure_array
    assert view is not copy.stored_exposure_array
    assert np.shares_memory(view, copy.stored_exposure_array)
