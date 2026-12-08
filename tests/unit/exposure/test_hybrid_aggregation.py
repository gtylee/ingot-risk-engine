"""Exact ordered reductions with vector sign splits and native PFE ranks."""
from datetime import date, timedelta
from math import floor

import numpy as np
import pytest

from ingot.exposure import (
    DiscountedMarkCube, NettingAssignments, TradeMarkCube,
    aggregate_exposures, aggregate_raw_exposures,
)
from ingot.scenario_identity import ScenarioIdentity


def _scalar_reference(values, labels, quantile):
    """Former scalar algorithm, including the running interpreter's sum."""
    npaths, ndates = values.shape[1:]
    marks = values.tolist()
    rank = floor(quantile * (npaths - 1) + .5)
    output = {}
    for net in dict.fromkeys(labels):
        inds = [i for i, label in enumerate(labels) if label == net]
        epe, ene, pfe = [], [], []
        for d in range(ndates):
            netted = [sum(marks[i][p][d] for i in inds) for p in range(npaths)]
            epe.append(sum(max(x, 0.) for x in netted) / npaths)
            ene.append(sum(max(-x, 0.) for x in netted) / npaths)
            pfe.append(max(sorted(netted)[rank], 0.))
        output[net] = (epe, ene, pfe)
    return output


@pytest.mark.parametrize("npaths,ndates", [(1,1), (2,16), (3,17), (4,33), (19,35)])
@pytest.mark.parametrize("quantile", [0., .1, .5, .95, 1.])
def test_hybrid_is_exact_on_block_boundaries_ties_and_near_cancellation(npaths, ndates, quantile):
    rng = np.random.default_rng(741 + npaths)
    # Three separated netting group trades contain cancellation that plain
    # pairwise/NumPy summation could lose. Interleaved and singleton groups
    # include duplicate equal ranks, zero signs, and subnormal amounts.
    shape = (6, npaths, ndates)
    values = rng.normal(0., 1.e16, shape)
    values[2] = rng.normal(0., 1., (npaths, ndates))
    values[4] = -values[0]
    values[1] = rng.choice([-0., 0., 7., -7., 1.e-300, -1.e-300], (npaths, ndates))
    values[3] = rng.choice([-0., 0., 3., -3.], (npaths, ndates))
    values[5] = rng.choice([-0., 0., 3., -3.], (npaths, ndates))
    values[[0,2,4],0,0] = [1.e16,1.,-1.e16]
    values[1,0,:] = -0.
    values[3,:,0] = -0.
    values[5,:,0] = -0.
    labels = ("offset", "singleton", "offset", "zero-pair", "offset", "zero-pair")
    ids = tuple(f"trade-{i}" for i in range(shape[0]))
    path_ids = tuple(f"path-{i}" for i in reversed(range(npaths)))
    dates = tuple(date(2025, 1, 1) + timedelta(days=30*i) for i in range(ndates))
    identity = ScenarioIdentity("hybrid", "EUR", "EUR", "LGM", dates[0], "ACT/365F", path_ids)
    assignments = NettingAssignments(ids, labels)
    expected = _scalar_reference(values, labels, quantile)

    for cube_cls, aggregate in ((TradeMarkCube, aggregate_raw_exposures),
                                (DiscountedMarkCube, aggregate_exposures)):
        cube = cube_cls(ids, dates, values, "EUR", "ACT/365F", path_ids, identity)
        profiles = aggregate(cube, assignments, quantile=quantile)
        assert tuple(profiles) == tuple(expected)
        for ns, result in profiles.items():
            assert result.identity == identity and result.dates == dates
            for field, target in zip(("epe","ene","pfe"), expected[ns], strict=True):
                # Hex comparisons also enforce signed-zero equivalence.
                assert tuple(x.hex() for x in getattr(result, field)) == tuple(
                    x.hex() for x in target)


def test_native_half_up_rank_is_not_quantile_interpolation():
    day = date(2025,1,1)
    paths = (0,1)
    identity = ScenarioIdentity("rank","EUR","EUR","LGM",day,"ACT/365F",paths)
    cube = TradeMarkCube(("a",),(day,),[[[1.],[9.]]],"EUR","ACT/365F",paths,identity)
    result = aggregate_raw_exposures(cube,NettingAssignments(("a",),("net",)),quantile=.5)
    assert result["net"].pfe == (9.,)


def test_overflow_still_fails_closed():
    day = date(2025,1,1)
    identity = ScenarioIdentity("overflow","EUR","EUR","LGM",day,"ACT/365F",(0,))
    cube = TradeMarkCube(("a","b"),(day,),[[[1.e308]],[[1.e308]]],
                         "EUR","ACT/365F",(0,),identity)
    with pytest.raises(ValueError,match="finite"):
        aggregate_raw_exposures(cube,NettingAssignments(("a","b"),("net","net")))
