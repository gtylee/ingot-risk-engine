from math import exp

import pytest

from ingot.stress.curve_nodes import CurveNodeShock, FxSpotShock


@pytest.mark.parametrize("relative", [True, False])
def test_node_stress_interpolates_shifts_on_selected_clock(relative):
    times = (0.5, 1., 2., 3., 4.)
    base_zero = (-0.01, 0.0, 0.01, 0.02, 0.03)
    base = tuple(exp(-t * z) for t, z in zip(times, base_zero))
    shock = CurveNodeShock((1., 3.), (-0.02, 0.04), relative)
    expected = tuple(exp(-t * (z + d * (z if relative else 1.0)))
                     for t, z, d in zip(times, base_zero, (-.02, -.02, .01, .04, .04)))
    assert shock.apply(times, base) == pytest.approx(expected, abs=1e-15, rel=0)
    assert base[0] > 1


def test_invalid_curve_and_fx_stresses_refuse():
    with pytest.raises(ValueError, match="increasing"):
        CurveNodeShock((2., 1.), (.1, .1), False)
    with pytest.raises(ValueError, match="positive finite"):
        FxSpotShock(-1, relative=True).apply(0.88)
    assert FxSpotShock(-0.05, relative=False).apply(.88) == pytest.approx(.83)
