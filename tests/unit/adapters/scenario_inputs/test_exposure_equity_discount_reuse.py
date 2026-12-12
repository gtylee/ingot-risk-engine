from datetime import date

import numpy as np
import pytest

from ingot.adapters.scenario_inputs import exposure_equity_marks as equity


def test_equity_curve_reuse_has_exact_date_role_and_source_identity():
    asof, later, expiry = (date(2025, 2, 4), date(2025, 3, 4), date(2025, 4, 4))
    calls = []
    source_vector = np.array([.97, .98], dtype=np.float64)

    def forecast(day, end):
        calls.append(("forecast", day, end))
        return .96 if day == asof else source_vector

    def payment(day, end):
        calls.append(("payment", day, end))
        return np.array([.91, .92], dtype=np.float64)

    fwd = equity._reuse_path_discount(forecast, path_count=2)
    pay = equity._reuse_path_discount(payment, path_count=2)
    assert fwd(asof, expiry) == fwd(asof, expiry) == .96
    first = fwd(later, expiry)
    assert first.dtype == np.float64
    assert not first.flags.writeable
    with pytest.raises(ValueError):
        first.setflags(write=True)
    source_vector[0] = .94
    second = fwd(later, expiry)
    assert second is not first
    np.testing.assert_array_equal(second, [.97, .98])
    np.testing.assert_array_equal(pay(later, expiry), [.91, .92])
    np.testing.assert_array_equal(pay(later, expiry), [.91, .92])
    np.testing.assert_array_equal(pay(asof, later), [.91, .92])
    fresh = equity._reuse_path_discount(forecast, path_count=2)
    np.testing.assert_array_equal(fresh(later, expiry), [.94, .98])
    assert calls == [
        ("forecast", asof, expiry), ("forecast", later, expiry),
        ("payment", later, expiry), ("payment", asof, later),
        ("forecast", later, expiry),
    ]


def test_equity_discount_cache_evicts_and_disables_if_a_vector_does_not_fit(monkeypatch):
    monkeypatch.setattr(equity, "_DISCOUNT_CACHE_PATH_BYTES", 48)
    today, first, second = date(2025, 2, 4), date(2025, 3, 4), date(2025, 4, 4)
    calls = []

    def path_discount(day, end):
        calls.append((day, end))
        return np.ones(3)

    assert equity._reuse_path_discount(path_discount, path_count=4) is path_discount
    cached = equity._reuse_path_discount(path_discount, path_count=3)
    for end in (first, first, second, second, first):
        np.testing.assert_array_equal(cached(today, end), np.ones(3))
    assert calls == [(today, first), (today, second), (today, first)]
