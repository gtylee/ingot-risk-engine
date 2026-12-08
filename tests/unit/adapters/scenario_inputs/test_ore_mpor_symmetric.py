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
    with pytest.raises(UnsupportedInputError, match="daily call and post"):
        ore_symmetric_default_exposure(cube, assignments,
            replace(terms, call_frequency="1W"), ledger, maturity=cube.dates[2], quantile=.95)
