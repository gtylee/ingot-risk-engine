"""Strict common risk identity and dependency-invariant scenario proofs."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from ingot.adapters.risk_inputs.market_risk_combined_axes import merge_risk_axes
from ingot.adapters.risk_inputs.market_risk_combined_credit import complete_credit_cross_scenarios
from ingot.risk_factors import BuiltNodeKey, RiskFactorKey, OREFactorLabel
from ingot.sensitivity.repricing import RepricedFactor, RepricedScenario, RepricingResult
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


def _shift(kind="DISCOUNT_CURVE", qualifier="GBP", node="discount-curve/gbp/GBP/1Y"):
    bucket = "pillar" if kind == "DISCOUNT_CURVE" else "tenor"
    key = RiskFactorKey(kind, qualifier, {bucket: "1Y"})
    label = "DiscountCurve" if kind == "DISCOUNT_CURVE" else "IndexCurve"
    return ResolvedShift(key, OREFactorLabel(label, qualifier, 0), BuiltNodeKey(node),
        "DiscountingCurves", "zero_rate", "decimal", "GBP", "interest_rate", .0001,
        "absolute", "forward")


def _result(shift, delta=5.):
    factor = RepricedFactor(shift, .0001, .0001, delta, 0.)
    return RepricingResult(100., (factor,), (RepricedScenario((shift.key,), "up", 100.+delta, "up", 1, 0),))


def _role():
    return SimpleNamespace(objects={"DiscountingCurves": SimpleNamespace(values={"GBP":"Yield/GBP/gbp"})})


def test_shared_axis_rejects_conflicting_source_id_base_value_and_shift():
    shift = _shift()
    axes = {}
    merge_risk_axes(axes, scope="first", role=_role(), repricing=_result(shift),
                    base_nodes={shift.key: .02})
    alias = replace(shift, source_key=BuiltNodeKey("DiscountingCurves/GBP/1Y"))
    merge_risk_axes(axes, scope="credit", role=_role(), repricing=_result(alias),
                    base_nodes={shift.key: .02})
    assert axes[shift.key].scopes == ("first", "credit")
    with pytest.raises(UnsupportedSensitivityError, match="incompatible"):
        merge_risk_axes(axes, scope="bad", role=_role(), repricing=_result(shift),
                        base_nodes={shift.key:.021})
    with pytest.raises(UnsupportedSensitivityError, match="incompatible"):
        merge_risk_axes(axes, scope="bad", role=_role(), repricing=_result(
            replace(shift, source_key=BuiltNodeKey("discount-curve/other/GBP/1Y"))),
            base_nodes={shift.key:.02})


def test_path_digest_receipt_cannot_substitute_equal_bytes(tmp_path, monkeypatch):
    from ingot.adapters.risk_inputs import market_risk_source_identity as identity

    source = tmp_path / "selected.xml"
    duplicate = tmp_path / "unrelated.xml"
    for path in (source, duplicate):
        path.write_text("same bytes")
    digest = sha256(source.read_bytes()).hexdigest()
    scope = object()
    monkeypatch.setattr(identity, "market_risk_source_paths", lambda s: {"portfolio": source})
    valuation = SimpleNamespace(scope=scope, source_sha256={"portfolio": digest})
    identity.assert_market_risk_source_subset(valuation, ((str(source), digest),))
    with pytest.raises(UnsupportedSensitivityError, match="source differs"):
        identity.assert_market_risk_source_subset(valuation, ((str(duplicate), digest),))
    source.write_text("changed")
    with pytest.raises(UnsupportedSensitivityError, match="source differs"):
        identity.assert_market_risk_source_subset(valuation, ((str(source), digest),))


def test_credit_cross_scenario_uses_source_proven_missing_projection_not_fitted():
    discount = _shift()
    projection = _shift("INDEX_CURVE", "GBP-LIBOR-3M", "index-curve/gbp3m/GBP-LIBOR-3M/1Y")
    axes = {}
    for shift in (discount, projection):
        merge_risk_axes(axes, scope="rates", role=_role(), repricing=_result(shift),
                        base_nodes={shift.key:.02})
    original = _result(discount)
    augmented, invariant = complete_credit_cross_scenarios(
        original, "GBP", axes, ((discount.key, projection.key),), compute_gamma=True)
    assert invariant == (projection.key,)
    assert augmented.factors[-1].delta_pnl == 0.
    assert augmented.scenarios[-1].npv == original.scenarios[0].npv
    assert augmented.scenarios[-1].rebuilt == 0 and augmented.scenarios[-1].reused == 1
    with pytest.raises(UnsupportedSensitivityError, match="nondependency"):
        complete_credit_cross_scenarios(_result(projection), "GBP", axes,
            ((discount.key, projection.key),), compute_gamma=True)
