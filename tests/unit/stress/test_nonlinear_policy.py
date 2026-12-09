"""End-to-end fixed-fidelity nonlinear policy, independent monetary checks."""
from dataclasses import replace

import pytest

from ingot.stress import StressSearchPolicy, search_nonlinear_with_policy
from ingot.stress.pricing_plan import NonlinearStressPlan
from ingot.stress.search_policy import search_with_policy, StressPolicySource
from tests.unit.stress.test_nonlinear_pricing import EXAMPLE, _assert_oracle


def test_actual_multicurrency_nonlinear_proxy_reprices_and_binds_every_receipt():
    prepared, domain, _ = EXAMPLE["build"]()
    result = search_nonlinear_with_policy(domain, prepared=prepared,
        policy=StressSearchPolicy(training_count=24, holdout_count=3,
            verify_count=3, adaptive_count=2, proposal_count=128))
    assert result.status == "complete", result.failure_reason
    assert result.exact_valuation_count == 33
    assert result.source.fidelity_id == prepared.plan.fidelity_id
    assert result.source.pricing_identity == prepared.plan.identity
    assert result.source.reporting_currency == "GBP"
    assert result.evaluation_mode == "native_fixed_coefficient_same_asof_nonlinear_repricing"
    assert not result.global_optimum_proven
    assert result.selected == max(result.evaluations, key=lambda row: row.loss)
    stage_samples = {}
    for attempt in result.attempts:
        assert attempt.request.source == result.source
        assert attempt.receipt.request_identity == attempt.request.identity
        assert domain.contains(attempt.evaluation.coordinates)
        stage_samples.setdefault(attempt.request.stage, attempt.evaluation)
    # Fresh independent local QL instruments and signed reporting currency
    # conversion verify every stage and the final selected observation.
    for row in (*stage_samples.values(), result.selected):
        if row.candidate_id.startswith("base"):
            independent = _assert_oracle(prepared, row.physical_values, exact_source=True)
        else:
            independent = _assert_oracle(prepared, row.physical_values)
        assert row.valuation == independent.valuation
        assert row.loss == result.base.npv - independent.valuation.npv

    fine, _, _ = EXAMPLE["build"](fine=True)
    assert fine.plan.fidelity_id != prepared.plan.fidelity_id
    with pytest.raises(ValueError, match="different pricing sources"):
        search_nonlinear_with_policy(domain, prepared=fine)
    with pytest.raises(ValueError, match="authenticated"):
        search_with_policy(domain, source=StressPolicySource(prepared.market.identity,
            prepared.plan.identity, prepared.plan.fidelity_id, prepared.plan.reporting_currency),
            evaluate=prepared.plan.evaluate_absolute)


def test_nonlinear_policy_counts_incompatible_fidelity_receipt(monkeypatch):
    prepared, domain, _ = EXAMPLE["build"]()
    evaluate = NonlinearStressPlan.evaluate_trades

    def wrong(self, values):
        return replace(evaluate(self, values), fidelity_id="incorrect")

    monkeypatch.setattr(NonlinearStressPlan, "evaluate_trades", wrong)
    result = search_nonlinear_with_policy(domain, prepared=prepared)
    assert result.status == "incomplete"
    assert result.exact_valuation_count == 1
    assert result.successful_exact_valuation_count == 0
    assert result.base is None and result.selected is None
    assert "fidelity" in result.failure_reason
