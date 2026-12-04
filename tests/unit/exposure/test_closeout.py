from datetime import date

import pytest

from ingot.collateral import CollateralizedCloseoutPaths
from ingot.exposure.closeout import (
    DefaultProbabilityIncrements, DeflatedCloseoutPaths, deflate_closeout_paths,
)
from ingot.exposure.kernels import NumerairePaths, TradeMarkCube, deflate_marks
from ingot.scenario_identity import ScenarioIdentity

D = lambda n: date(2025, 1, n)
DATES = (D(1), D(2), D(3), D(4))
IDENTITY = ScenarioIdentity("closeout-run", "EUR", "EUR", "risk_neutral", D(1),
                            "ACT/365", (3, 7))


def raw_closeout(defaults=(D(2),), closes=(D(3),), values=((40.0, -20.0),), identity=IDENTITY):
    return CollateralizedCloseoutPaths(defaults, closes, values,
                                       tuple((0.0,) * len(identity.path_ids) for _ in defaults),
                                       "EUR", identity, "ns-1")


def numeraires(dates=DATES, values=((1, 2, 3, 4), (1, 2, 3, 4)), identity=IDENTITY):
    return NumerairePaths(dates, values, "ACT/365", identity.path_ids, identity)


def probabilities(defaults=(D(2),), values=(.25,), identity=IDENTITY):
    return DefaultProbabilityIncrements(defaults, values, identity)


def test_deflates_at_closeout_tau_but_keeps_probability_mass_indexed_at_default_t():
    # N(default)=2 and N(closeout)=4: closeout values must divide by 4.
    out = deflate_closeout_paths(raw_closeout(closes=(D(4),)), numeraires(), probabilities())
    assert out.values == ((10.0, -5.0),)
    assert out.default_dates == (D(2),)
    assert out.closeout_dates == (D(4),)
    assert out.deflation_dates == (D(4),)
    assert out.default_probabilities.dates == (D(2),)
    assert out.default_probabilities.increments == (.25,)
    assert out.deflation_convention == "numeraire_at_closeout"
    assert out.netting_set == "ns-1"
    with pytest.raises(TypeError, match="raw CollateralizedCloseoutPaths"):
        deflate_closeout_paths(out, numeraires(), probabilities())


def test_zero_mpor_matches_ordinary_mark_deflation_at_the_same_date():
    defaults = (D(2), D(3))
    raw_values = ((20.0, -12.0), (30.0, 16.0))
    closeout = raw_closeout(defaults, defaults, raw_values)
    nums = numeraires()
    pd = probabilities(defaults, (0.0, 0.0))
    out = deflate_closeout_paths(closeout, nums, pd)
    cube = TradeMarkCube(("trade-1",), DATES,
                         (((0.0, 20.0, 30.0, 0.0), (0.0, -12.0, 16.0, 0.0)),),
                         "EUR", "ACT/365", IDENTITY.path_ids, IDENTITY)
    ordinary = deflate_marks(cube, nums)
    expected = tuple(tuple(ordinary.values[0][p][DATES.index(d)] for p in range(2))
                     for d in defaults)
    assert out.values == expected
    assert out.default_probabilities.increments == (0.0, 0.0)


def test_rejects_missing_exact_closeout_numeraire_date():
    with pytest.raises(ValueError, match="exact numeraire grid"):
        deflate_closeout_paths(raw_closeout(closes=(D(4),)),
                               numeraires(dates=DATES[:-1], values=((1, 2, 3), (1, 2, 3))),
                               probabilities())


def test_rejects_probability_dates_not_default_dates():
    with pytest.raises(ValueError, match="exact default dates t"):
        deflate_closeout_paths(raw_closeout(), numeraires(), probabilities((D(3),), (.25,)))


def test_rejects_identity_or_order_mismatch():
    other = ScenarioIdentity("other-run", "EUR", "EUR", "risk_neutral", D(1),
                             "ACT/365", IDENTITY.path_ids)
    with pytest.raises(ValueError, match="identities must match"):
        deflate_closeout_paths(raw_closeout(), numeraires(identity=other), probabilities())
    reversed_identity = ScenarioIdentity("closeout-run", "EUR", "EUR", "risk_neutral", D(1),
                                         "ACT/365", (7, 3))
    reversed_nums = numeraires(values=((1, 2, 3, 4), (1, 2, 3, 4)), identity=reversed_identity)
    with pytest.raises(ValueError, match="identities must match"):
        deflate_closeout_paths(raw_closeout(), reversed_nums, probabilities())


def test_output_dataclass_rejects_axes_shape_and_identity_mismatch():
    with pytest.raises(ValueError, match="closeout date axis tau"):
        DeflatedCloseoutPaths(default_dates=(D(2),), closeout_dates=(D(3),), deflation_dates=(D(2),),
                              values=((1, 2),), currency="EUR", netting_set="ns-1", identity=IDENTITY,
                              default_probabilities=probabilities())
    with pytest.raises(ValueError, match="dimensions"):
        DeflatedCloseoutPaths(default_dates=(D(2),), closeout_dates=(D(3),), deflation_dates=(D(3),),
                              values=((1,), (2,)), currency="EUR", netting_set="ns-1", identity=IDENTITY,
                              default_probabilities=probabilities())
    with pytest.raises(ValueError, match="default probability increments"):
        DeflatedCloseoutPaths(default_dates=(D(2),), closeout_dates=(D(3),), deflation_dates=(D(3),),
                              values=((1, 2),), currency="EUR", netting_set="ns-1", identity=IDENTITY,
                              default_probabilities=probabilities((D(3),), (.1,)))
