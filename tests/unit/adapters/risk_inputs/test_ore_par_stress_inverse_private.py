from __future__ import annotations

from dataclasses import replace

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.ore_par_stress_inverse_private import (
    PrivateParStressInversionError, invert_private_absolute_par_shifts,
)
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars
from ingot.adapters.risk_inputs.ore_zero_to_par_private import SpreadedParCurveRole
from ingot.market_builders.spreaded_stress_curve import SpreadedStressCurve
from ingot.risk_factors import RiskFactorKey
from tests.unit.adapters.risk_inputs.test_ore_zero_to_par_private import _private_case


def _aligned_case():
    instruments, base, original_roles = _private_case((0.0, 0.0, 0.0))
    _, pillars = par_quotes_and_pillars(instruments, base, at_par=True)
    asof = ql.Date(base.asof.day, base.asof.month, base.asof.year)
    source = base.discount_curves["EUR"]
    state = original_roles[0].state
    aligned = replace(
        state,
        shift_times=tuple(float(source.dayCounter().yearFraction(asof, pillars[item.key]))
                          for item in instruments),
    )
    roles = (
        SpreadedParCurveRole("discount", "EUR", aligned, original_roles[0].query_dates),
        SpreadedParCurveRole("forward", "EUR-ESTER", aligned, original_roles[1].query_dates),
    )
    return instruments, base, roles


def test_private_absolute_inverse_preserves_zero_and_reprices_ordered_targets():
    instruments, base, roles = _aligned_case()
    ordered = tuple(item.key for item in instruments)
    two_year = ordered[1]
    three_year = ordered[2]

    identity = invert_private_absolute_par_shifts(
        instruments, base, roles, ordered, {}, at_par=True)
    assert all(value == pytest.approx(0.0, abs=1e-12) for value in identity.zero_shifts.values())
    assert all(abs(value) <= 1e-12 for value in identity.quote_residuals.values())

    first = invert_private_absolute_par_shifts(
        instruments, base, roles, ordered, {two_year: 0.01, three_year: 0.01}, at_par=True)
    changed = invert_private_absolute_par_shifts(
        instruments, base, roles, ordered, {two_year: 0.01, three_year: 0.012}, at_par=True)
    assert first.zero_shifts[two_year] == pytest.approx(changed.zero_shifts[two_year], abs=1e-10)
    assert first.zero_shifts[three_year] != pytest.approx(changed.zero_shifts[three_year], abs=1e-6)
    assert max(abs(value) for value in first.quote_residuals.values()) < 1e-8
    assert max(abs(value) for value in changed.quote_residuals.values()) < 1e-8


@pytest.mark.parametrize("kwargs", [
    {"shift_type": "Relative"},
    {"unit": "bp"},
])
def test_private_inverse_rejects_relative_or_wrong_units(kwargs):
    instruments, base, roles = _aligned_case()
    with pytest.raises(PrivateParStressInversionError, match="absolute decimal-rate"):
        invert_private_absolute_par_shifts(
            instruments, base, roles, tuple(item.key for item in instruments), {},
            at_par=True, **kwargs)


def test_private_inverse_rejects_unaligned_grid_and_out_of_scope_key():
    instruments, base, roles = _private_case((0.0, 0.0, 0.0))
    with pytest.raises(PrivateParStressInversionError, match="aligned maturity grid"):
        invert_private_absolute_par_shifts(
            instruments, base, roles, tuple(item.key for item in instruments), {}, at_par=True)

    instruments, base, roles = _aligned_case()
    outside = RiskFactorKey("INDEX_CURVE", "OTHER", {"tenor": "2Y"})
    with pytest.raises(PrivateParStressInversionError, match="out-of-scope"):
        invert_private_absolute_par_shifts(
            instruments, base, roles, tuple(item.key for item in instruments),
            {outside: 0.01}, at_par=True)


def test_private_inverse_rejects_unbracketed_and_ill_conditioned_targets():
    instruments, base, roles = _aligned_case()
    ordered = tuple(item.key for item in instruments)
    with pytest.raises(PrivateParStressInversionError, match="not bracketed"):
        invert_private_absolute_par_shifts(
            instruments, base, roles, ordered, {ordered[1]: 0.01}, at_par=True,
            lower_bound=-1e-5, upper_bound=1e-5)
    with pytest.raises(PrivateParStressInversionError, match="ill-conditioned"):
        invert_private_absolute_par_shifts(
            instruments, base, roles, ordered, {ordered[1]: 0.01}, at_par=True,
            min_abs_slope=2.0)
