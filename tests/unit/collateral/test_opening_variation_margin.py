from datetime import date, timedelta
from hashlib import sha256

import numpy as np
import pytest

from ingot.adapters.ore_csa_source import read_opening_balances
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import ore_symmetric_default_exposure
from ingot.adapters.source_binding import BoundSourceFile
from ingot.collateral.ore_request_types import NettingSetTerms, OpeningVariationMargin
from ingot.collateral.remuneration import CollateralFxPaths
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments
from ingot.scenario_identity import ScenarioIdentity


@pytest.mark.parametrize(("net", "net_mark", "opening", "exposure"),
                         [("A", 100., 40., 60.), ("B", -100., -25., -75.)])
def test_opening_vm_on_one_legal_net(net, net_mark, opening, exposure):
    asof = date(2024, 1, 2)
    dates = (asof, asof + timedelta(days=1))
    paths = (0, 1)
    identity = ScenarioIdentity("run", "GBP", "GBP", "LGM", asof, "ACT/365", paths)
    cube = DiscountedMarkCube(("swap", "option", "forward"), dates,
                              [[[130., 100.]] * 2, [[-30., 0.]] * 2, [[-100., -100.]] * 2],
                              "GBP", "ACT/365", paths, identity)
    assignments = NettingAssignments(cube.trade_ids, ("A", "A", "B"))
    # With MTA 80, the opening shortfall is below MTA, so native first
    # seeds the projected account at zero, then calls the full mark.
    terms = NettingSetTerms(net, "GBP", "GBP-SONIA", 0., 0., 80., 80.,
                            0., "FIXED", "1D", "1D", "2W", 14, 0., 0., ("GBP",))
    ledger = PathwiseFixingLedger(
        "GBP-SONIA", "GBP", "Actual/365 (Fixed)", "SONIA", dates, dates,
        dates, tuple(day + timedelta(days=1) for day in dates),
        (1 / 365,) * 2, ((0., 0.),) * 2, paths, identity, "a" * 64,
    )
    kwargs = dict(maturity=dates[-1], quantile=0.95)
    vm = OpeningVariationMargin(net, "GBP", opening)
    base = ore_symmetric_default_exposure(cube, assignments, terms, ledger, **kwargs)
    got = ore_symmetric_default_exposure(cube, assignments, terms, ledger, opening_vm=vm, **kwargs)
    assert got.expected_collateral[0] == net_mark
    assert got.profiles.epe[0] == max(exposure, 0.)
    assert got.profiles.ene[0] == max(-exposure, 0.)
    np.testing.assert_array_equal(base.settled_collateral_array, [[net_mark, net_mark]])
    np.testing.assert_array_equal(got.settled_collateral_array, [[0., 0.]])
    with pytest.raises(UnsupportedInputError, match="opening variation margin"):
        ore_symmetric_default_exposure(cube, assignments, terms, ledger, **kwargs,
                                       opening_vm=OpeningVariationMargin(net, "USD", opening))


@pytest.mark.parametrize(("net", "currency", "im", "vm", "count"), [
    ("inactive", "GBP", "0", "40", 1),
    ("A", "USD", "0", "40", 1),
    ("A", "GBP", "0", "40", 2),
    ("A", "GBP", "0", "NaN", 1),
    ("A", "GBP", "5", "40", 1),
])
def test_opening_balance_binding_refuses_ambiguous_or_unrepresented_rows(tmp_path, net, currency, im, vm, count):
    terms = NettingSetTerms("A", "GBP", "GBP-SONIA", 0., 0., 0., 0.,
                            0., "FIXED", "1D", "1D", "2W", 14, 0., 0., ("GBP",))
    row = (f"<CollateralBalance><NettingSetId>{net}</NettingSetId>"
           f"<Currency>{currency}</Currency><InitialMargin>{im}</InitialMargin>"
           f"<VariationMargin>{vm}</VariationMargin></CollateralBalance>")
    raw = f"<CollateralBalances>{row * count}</CollateralBalances>".encode()
    bound = BoundSourceFile(tmp_path / "opening.xml", raw, sha256(raw).hexdigest())
    with pytest.raises(UnsupportedInputError, match="opening collateral"):
        read_opening_balances(bound, {"A": terms}, "GBP")


def test_foreign_opening_vm_uses_asof_spot_and_csa_account_currency():
    asof = date(2024, 1, 2)
    dates = (asof, asof + timedelta(days=1))
    paths = (0, 1)
    identity = ScenarioIdentity("foreign", "GBP", "GBP", "LGM", asof, "ACT/365", paths)
    cube = DiscountedMarkCube(("swap",), dates, [[[100., 100.], [100., 100.]]],
                              "GBP", "ACT/365", paths, identity)
    terms = NettingSetTerms("A", "USD", "USD-FedFunds", 0., 0., 0., 0., 0.,
                            "FIXED", "1D", "1D", "2W", 14, 0., 0., ("USD",))
    fx = CollateralFxPaths("USD", dates, ((1.25, 1.25), (1.2, 1.3)), identity)
    ledger = PathwiseFixingLedger(
        "USD-FedFunds", "USD", "Actual/360", "USD-FedFunds", dates, dates,
        dates, tuple(day + timedelta(days=1) for day in dates), (1 / 360,) * 2,
        ((0., 0.),) * 2, paths, identity, "b" * 64, fx,
    )
    assignments = NettingAssignments(("swap",), ("A",))
    got = ore_symmetric_default_exposure(
        cube, assignments, terms, ledger, maturity=dates[-1], quantile=.95,
        opening_vm=OpeningVariationMargin("A", "USD", 40.),
    )
    assert got.profiles.epe[0] == pytest.approx(50.)
    assert got.profiles.ene[0] == 0.


@pytest.mark.parametrize("mark,im,expected_epe,expected_ene", [
    (100., 20., 75., 0.),
    (100., -20., 125., 0.),
    (-100., 20., 0., 100.),
    (-100., -20., 0., 100.),
    (10., 20., 0., 0.),
    (0., 20., 0., 0.),
    (0., -20., 25., 0.),
])
def test_signed_foreign_opening_im_asymmetry_and_future_invariance(
    mark, im, expected_epe, expected_ene,
):
    asof = date(2024, 1, 2)
    dates = (asof, asof + timedelta(days=1))
    paths = (0, 1)
    identity = ScenarioIdentity("foreign-im", "GBP", "GBP", "LGM", asof, "ACT/365", paths)
    cube = DiscountedMarkCube(("swap",), dates, [[[mark, 100.], [mark, 100.]]],
                              "GBP", "ACT/365", paths, identity)
    terms = NettingSetTerms("A", "USD", "USD-FedFunds", 0., 0., 0., 0., 0.,
                            "FIXED", "1D", "1D", "2W", 14, 0., 0., ("USD",))
    fx = CollateralFxPaths("USD", dates, ((1.25, 1.25), (1.2, 1.3)), identity)
    ledger = PathwiseFixingLedger(
        "USD-FedFunds", "USD", "Actual/360", "USD-FedFunds", dates, dates, dates,
        tuple(day + timedelta(days=1) for day in dates), (1 / 360,) * 2,
        ((0., 0.),) * 2, paths, identity, "c" * 64, fx,
    )
    assignments = NettingAssignments(("swap",), ("A",))
    kwargs = dict(maturity=dates[-1], quantile=.95)
    base = ore_symmetric_default_exposure(cube, assignments, terms, ledger, **kwargs)
    actual = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
                                            opening_im=im, **kwargs)
    assert actual.profiles.epe[0] == pytest.approx(expected_epe)
    assert actual.profiles.ene[0] == pytest.approx(expected_ene)
    assert actual.profiles.pfe[0] == pytest.approx(expected_epe)
    assert actual.profiles.epe[1:] == base.profiles.epe[1:]
    assert actual.profiles.ene[1:] == base.profiles.ene[1:]
    assert actual.profiles.pfe[1:] == base.profiles.pfe[1:]
    np.testing.assert_array_equal(actual.settled_collateral_array, base.settled_collateral_array)


@pytest.mark.parametrize("mark,im,expected_epe,expected_ene", [
    (10., 20., 0., 0.),
    (-10., 20., 0., 10.),
    (10., -20., 30., 0.),
])
def test_signed_domestic_opening_im_asymmetry(mark, im, expected_epe, expected_ene):
    asof = date(2024, 1, 2)
    dates = (asof, asof + timedelta(days=1))
    paths = (0, 1)
    identity = ScenarioIdentity("domestic-im", "GBP", "GBP", "LGM", asof, "ACT/365", paths)
    cube = DiscountedMarkCube(("swap",), dates, [[[mark, 100.], [mark, 100.]]],
                              "GBP", "ACT/365", paths, identity)
    terms = NettingSetTerms("A", "GBP", "GBP-SONIA", 0., 0., 0., 0., 0.,
                            "FIXED", "1D", "1D", "2W", 14, 0., 0., ("GBP",))
    ledger = PathwiseFixingLedger(
        "GBP-SONIA", "GBP", "Actual/365 (Fixed)", "GBP-SONIA", dates, dates, dates,
        tuple(day + timedelta(days=1) for day in dates), (1 / 365,) * 2,
        ((0., 0.),) * 2, paths, identity, "d" * 64,
    )
    result = ore_symmetric_default_exposure(
        cube, NettingAssignments(("swap",), ("A",)), terms, ledger,
        maturity=dates[-1], quantile=.95, opening_im=im,
    )
    assert result.profiles.epe[0] == pytest.approx(expected_epe)
    assert result.profiles.ene[0] == pytest.approx(expected_ene)
    assert result.profiles.pfe[0] == pytest.approx(expected_epe)


def test_nonzero_opening_vm_and_im_refuse_at_shared_margin_boundary():
    asof = date(2024, 1, 2)
    dates = (asof, asof + timedelta(days=1))
    paths = (0, 1)
    identity = ScenarioIdentity("mixed-opening", "GBP", "GBP", "LGM", asof, "ACT/365", paths)
    cube = DiscountedMarkCube(("swap",), dates, [[[100., 100.], [100., 100.]]],
                              "GBP", "ACT/365", paths, identity)
    terms = NettingSetTerms("A", "GBP", "GBP-SONIA", 0., 0., 0., 0., 0.,
                            "FIXED", "1D", "1D", "2W", 14, 0., 0., ("GBP",))
    ledger = PathwiseFixingLedger(
        "GBP-SONIA", "GBP", "Actual/365 (Fixed)", "GBP-SONIA", dates, dates, dates,
        tuple(day + timedelta(days=1) for day in dates), (1 / 365,) * 2,
        ((0., 0.),) * 2, paths, identity, "e" * 64,
    )
    with pytest.raises(UnsupportedInputError, match="requires zero opening VM"):
        ore_symmetric_default_exposure(
            cube, NettingAssignments(("swap",), ("A",)), terms, ledger,
            maturity=dates[-1], quantile=.95,
            opening_vm=OpeningVariationMargin("A", "GBP", 5.), opening_im=20.,
        )


def test_opening_im_is_admitted_only_when_route_explicitly_supports_it(tmp_path):
    terms = NettingSetTerms("A", "USD", "USD-FedFunds", 0., 0., 0., 0.,
                            0., "FIXED", "1D", "1D", "2W", 14, 0., 0., ("USD",))
    raw = (b"<CollateralBalances><CollateralBalance><NettingSetId>A</NettingSetId>"
           b"<Currency>USD</Currency><InitialMargin>20000</InitialMargin>"
           b"<VariationMargin>0</VariationMargin></CollateralBalance></CollateralBalances>")
    bound = BoundSourceFile(tmp_path / "opening.xml", raw, sha256(raw).hexdigest())
    with pytest.raises(UnsupportedInputError, match="supported IM"):
        read_opening_balances(bound, {"A": terms}, "GBP", allow_foreign=True)
    result = read_opening_balances(bound, {"A": terms}, "GBP", allow_foreign=True,
                                   allow_initial_margin=True)
    assert result["A"].initial_margin == 20000.
    assert result["A"].vm.amount == 0.
