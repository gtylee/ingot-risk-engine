from __future__ import annotations

from math import exp

import pytest

from ingot.sensitivity import ShiftSpec, bump_and_reprice


@pytest.mark.parametrize("scheme,expected", [
    ("forward", 8.3), ("backward", 7.7), ("central", 8.0),
])
def test_quadratic_shift_scaled_pnl_and_derivatives(scheme: str, expected: float) -> None:
    # f(x)=3x²+2x+1 at x=1, h=.1, reporting target=.2.
    result = bump_and_reprice({"x": 1.0}, [ShiftSpec("x", .1, scheme=scheme, target_size=.2)],
                              lambda v: 3 * v["x"] ** 2 + 2 * v["x"] + 1)
    factor = result.factors[0]
    assert factor.actual_shift == pytest.approx(.1)
    assert factor.scale == pytest.approx(2)
    assert factor.delta_derivative == pytest.approx(expected, abs=1e-12)
    assert factor.delta_pnl == pytest.approx(expected * .2, abs=1e-12)
    assert factor.gamma_derivative == pytest.approx(6, abs=1e-12)
    assert factor.gamma_pnl == pytest.approx(.24, abs=1e-12)


def test_cross_is_joint_up_inclusion_exclusion_and_order_is_stable() -> None:
    base = {"y": 3.0, "x": 2.0}
    seen = []

    def price(values):
        seen.append(values)
        with pytest.raises(TypeError):
            values["x"] = 99
        return 5 * values["x"] * values["y"] - 2 * values["x"] + values["y"]

    result = bump_and_reprice(
        base, [ShiftSpec("x", .1, target_size=.2), ShiftSpec("y", .2, target_size=.3)],
        price, cross_pairs=[("y", "x")],
    )
    assert [(s.kind, s.factors) for s in result.scenarios] == [
        ("base", ()), ("up", ("x",)), ("down", ("x",)),
        ("up", ("y",)), ("down", ("y",)), ("joint_up", ("x", "y")),
    ]
    assert len(seen) == 6
    assert base == {"y": 3.0, "x": 2.0}
    assert result.crosses[0].cross_derivative == pytest.approx(5, abs=1e-12)
    assert result.crosses[0].cross_gamma_pnl == pytest.approx(.3, abs=1e-12)
    assert result.factors[0].delta_derivative == pytest.approx(13, abs=1e-12)
    assert result.factors[1].delta_derivative == pytest.approx(11, abs=1e-12)


def test_relative_shift_and_linear_fx_forward() -> None:
    result = bump_and_reprice({"spot": 1.25},
                              [ShiftSpec("spot", .01, kind="relative", target_size=.025)],
                              lambda v: 4 * v["spot"] - 3)
    factor = result.factors[0]
    assert factor.actual_shift == pytest.approx(.0125)
    assert factor.delta_pnl == pytest.approx(.1, abs=1e-12)
    assert factor.gamma_pnl == pytest.approx(0, abs=1e-12)


def test_discount_bond_delta_converges_with_bump() -> None:
    rate, maturity = .04, 3.0
    exact = -maturity * exp(-rate * maturity)
    errors = []
    for h in (.01, .005):
        result = bump_and_reprice({"rate": rate}, [ShiftSpec("rate", h)],
                                  lambda v: exp(-v["rate"] * maturity))
        errors.append(abs(result.factors[0].delta_derivative - exact))
        assert result.factors[0].delta_derivative < 0
    assert errors[1] < errors[0] / 3


@pytest.mark.parametrize("spec,base", [
    (ShiftSpec("x", .01, kind="relative"), {"x": 0.0}),
    (ShiftSpec("x", .01, kind="relative"), {"x": -1.0}),
])
def test_ambiguous_relative_bump_rejected(spec, base) -> None:
    with pytest.raises(ValueError, match="relative shifts"):
        bump_and_reprice(base, [spec], lambda v: v["x"])


@pytest.mark.parametrize("kwargs", [
    {"size": 0}, {"size": float("nan")}, {"size": .1, "down_size": .2},
    {"size": .1, "target_size": 0}, {"size": .1, "scheme": "other"},
])
def test_invalid_shift_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        ShiftSpec("x", **kwargs)


def test_duplicate_cross_and_nonfinite_price_rejected() -> None:
    shifts = [ShiftSpec("x", .1), ShiftSpec("y", .1)]
    with pytest.raises(ValueError, match="duplicate cross"):
        bump_and_reprice({"x": 1, "y": 2}, shifts, lambda v: v["x"],
                         cross_pairs=[("x", "y"), ("y", "x")])
    with pytest.raises(ValueError, match="scenario NPV"):
        bump_and_reprice({"x": 1}, shifts[:1], lambda v: float("inf"))
