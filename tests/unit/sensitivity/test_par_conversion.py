import pytest

from ingot.risk_factors import (BuiltNodeKey, RiskFactorDefinition,
                                RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.par_conversion import (
    ParConversionError,
    ParJacobian,
    convert_zero_to_par,
    extract_par_jacobian,
)


R = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "1Y"})
S = RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-6M", {"tenor": "2Y"})


def registry():
    return RiskFactorRegistry(RiskFactorDefinition(k, "zero_rate", "decimal", "EUR",
                                               "interest_rate", BuiltNodeKey(source))
                              for k, source in ((R, "node:EUR1D:1Y"),
                                                (S, "node:EUR6M:2Y")))


def test_coupled_jacobian_orientation_and_bump_pnl():
    # J[raw,par] = [[2,1],[1,3]]; par derivatives [4,5] imply raw [13,19].
    jacobian = ParJacobian((R, S), (R, S), ((2.0, 1.0), (1.0, 3.0)))
    raw_shift = {R: 0.0001, S: 0.0002}
    zero_pnl = {R: 13 * raw_shift[R], S: 19 * raw_shift[S]}
    par_shift = {R: 0.0003, S: 0.0004}
    result = convert_zero_to_par(jacobian, registry(), zero_pnl, raw_shift, par_shift)
    assert result == pytest.approx({R: 4 * par_shift[R], S: 5 * par_shift[S]}, abs=1e-14)
    # Independent finite bumps in the linear par-quote map recover J columns.
    def quotes(raw):
        return (2 * raw[R] + raw[S], raw[R] + 3 * raw[S])
    for col, key in enumerate((R, S)):
        bump = {R: 0.0, S: 0.0}
        bump[key] = 1e-5
        assert quotes(bump)[0] / 1e-5 == jacobian.values[0][col]
        assert quotes(bump)[1] / 1e-5 == jacobian.values[1][col]


def test_rank_and_unit_guards():
    args = (registry(), {R: 1.0, S: 2.0}, {R: 0.0001, S: 0.0001},
            {R: 0.0001, S: 0.0001})
    with pytest.raises(ParConversionError, match="rank deficient"):
        convert_zero_to_par(ParJacobian((R, S), (R, S), ((1.0, 2.0), (2.0, 4.0))), *args)
    with pytest.raises(ParConversionError, match="exactly match"):
        convert_zero_to_par(ParJacobian((R, S), (R, S), ((1.0, 0.0), (0.0, 1.0))),
                            args[0], {R: 1.0}, args[2], args[3])
    with pytest.raises(ParConversionError, match="positive decimal"):
        convert_zero_to_par(ParJacobian((R, S), (R, S), ((1.0, 0.0), (0.0, 1.0))),
                            args[0], args[1], {R: 0.0, S: 0.0001}, args[3])


def test_ore_requires_same_semantic_keys_but_permutation_is_valid():
    other = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "2Y"})
    with pytest.raises(ParConversionError, match="key sets must be equal"):
        ParJacobian((R, S), (other, S), ((1.0, 0.0), (0.0, 1.0)))
    # Rows [R,S], columns [S,R]. J maps par derivatives [5,4]
    # to raw derivatives [13,19], preserving explicit factor identities.
    jacobian = ParJacobian((R, S), (S, R), ((1.0, 2.0), (3.0, 1.0)))
    out = convert_zero_to_par(jacobian, registry(), {R: 0.0013, S: 0.0019},
                              {R: 0.0001, S: 0.0001},
                              {R: 0.0003, S: 0.0004})
    assert out == pytest.approx({R: 0.0012, S: 0.002}, abs=1e-14)


def test_alternate_currency_uses_registered_node_source_and_missing_binding_fails_closed():
    usd = RiskFactorKey("DISCOUNT_CURVE", "USD", {"pillar": "1Y"})
    usd_registry = RiskFactorRegistry((RiskFactorDefinition(
        usd, "zero_rate", "decimal", "USD", "interest_rate", BuiltNodeKey("node:USD1D:1Y")),))
    values = extract_par_jacobian({usd: 0.02}, (usd,), {usd: 1e-5},
                                  lambda nodes: {usd: 2.0 * nodes[usd]}, usd_registry)
    assert values.values[0][0] == pytest.approx(2.0, abs=1e-10)
    converted = convert_zero_to_par(values, usd_registry, {usd: 6e-5},
                                    {usd: 1e-4}, {usd: 2e-4})
    assert converted == pytest.approx({usd: 6e-5}, abs=1e-14)

    with pytest.raises(ParConversionError, match="missing from the source-configured registry"):
        extract_par_jacobian({usd: 0.02}, (usd,), {usd: 1e-5},
                             lambda nodes: {usd: nodes[usd]}, RiskFactorRegistry())
    mismatched = RiskFactorRegistry((RiskFactorDefinition(
        usd, "zero_rate", "decimal", "EUR", "interest_rate", BuiltNodeKey("node:USD1D:1Y")),))
    with pytest.raises(ParConversionError, match="currency"):
        extract_par_jacobian({usd: 0.02}, (usd,), {usd: 1e-5},
                             lambda nodes: {usd: nodes[usd]}, mismatched)
