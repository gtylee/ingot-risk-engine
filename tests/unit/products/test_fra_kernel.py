import pytest

from ingot.products.fra import fra_settlement_amount


def test_advance_and_arrears_settlement_and_position_sign():
    advance = fra_settlement_amount(10_000_000, .03, .035, .5,
                                    long=True, settled_in_advance=True)
    arrears = fra_settlement_amount(10_000_000, .03, .035, .5,
                                    long=True, settled_in_advance=False)
    assert advance == pytest.approx(10_000_000 * .005 * .5 / (1 + .035 * .5))
    assert arrears == pytest.approx(10_000_000 * .005 * .5)
    assert fra_settlement_amount(10_000_000, .03, .035, .5,
                                 long=False, settled_in_advance=True) == -advance


@pytest.mark.parametrize("kwargs", [
    {"notional": 0}, {"accrual_fraction": 0}, {"forward": float("nan")},
    {"forward": -3.0},
])
def test_invalid_fra_settlement_inputs_fail_closed(kwargs):
    values = dict(notional=1_000_000, strike=.03, forward=.04,
                  accrual_fraction=.5, long=True, settled_in_advance=True)
    values.update(kwargs)
    with pytest.raises(ValueError):
        fra_settlement_amount(**values)
