import numpy as np
import pytest

from ingot.cashflows.path_valuation import add_dated_cashflow_paths


def test_local_cashflow_marks_and_payment_ledger_use_explicit_discount_and_fx():
    marks = np.zeros((3, 2))
    paid = np.zeros_like(marks)
    fx = np.array([[1.2, 1.3], [1.1, 1.2], [1.0, 1.1]])
    add_dated_cashflow_paths(marks, paid, payment_row=2, amount_local=100.0,
        discount_factors=np.array([1.0, .9, .8]), fx_local_to_base=fx)
    np.testing.assert_allclose(marks[0], [96.0, 104.0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(marks[1], [100 * .8 / .9 * 1.1,
                                          100 * .8 / .9 * 1.2], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(marks[2], [0.0, 0.0])
    np.testing.assert_allclose(paid[2], [100.0, 110.0], rtol=0, atol=2e-14)


def test_path_cashflow_shape_and_discount_mismatch_is_rejected():
    marks = np.zeros((2, 3))
    with pytest.raises(ValueError, match="mismatched shapes"):
        add_dated_cashflow_paths(marks, marks.copy(), payment_row=1,
            amount_local=1.0, discount_factors=np.ones(3), fx_local_to_base=np.ones((2, 3)))
