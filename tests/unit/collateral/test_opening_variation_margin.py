from datetime import date, timedelta
from hashlib import sha256

import numpy as np
import pytest

from ingot.adapters.report_inputs.exposure_ccs_xva_source import _read_opening_balances
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import ore_symmetric_default_exposure
from ingot.adapters.source_binding import BoundSourceFile
from ingot.collateral.ore_request_types import NettingSetTerms, OpeningVariationMargin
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
        _read_opening_balances(bound, {"A": terms}, "GBP")
