"""Exact stress candidate verification without another pricing engine."""
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from ingot import Portfolio
from ingot.market_graph.cache import stable_digest
from ingot.sensitivity.repricing import ScenarioValuation
from ingot.stress import (
    BasisPoints, Percent, RatesLimit, FxLimit, VolatilityLimit,
    StressCandidate, StressObjective, StressDomain,
    prepare_batched_stress_market, search_batched_stress_candidates,
    search_stress_candidates,
)
from tests.unit.market_risk.test_batched_exact import _source, _oracle
from tests.unit.market_risk.test_batched_optionlets import mixed_source
from tests.unit.stress.test_domain import _market, _rules


def test_exact_candidate_set_selection_and_reverse_scope():
    book, market, keys = _market()
    fin = keys[3]
    domain = StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules())
    vectors = []
    for move in (0., 100., 200., 350.):
        mapping = dict.fromkeys(keys, 0.)
        mapping[fin] = move
        vectors.append(domain.coordinates(mapping))
    candidates = tuple(StressCandidate(f"s{i}", vector) for i, vector in enumerate(vectors))
    calls = []

    def exact_test_callback(values):
        # Synthetic callback contract, not a claim of a credit product model.
        calls.append(values)
        return ScenarioValuation(-1e6 * values[fin], stable_digest(values))

    result = search_stress_candidates(domain, candidates=candidates, evaluate=exact_test_callback)
    assert result.selected.candidate_id == "s3"
    assert result.selected.loss == pytest.approx(35000.)
    assert result.selected.severity == 1.
    assert result.exact_valuation_count == 5 == len(calls)
    assert result.evaluation_mode == "caller_declared_exact_repricing"
    assert result.scope == "supplied_feasible_candidates_only"
    assert result.global_optimum_proven is False
    assert result.target_reached is None

    reverse = search_stress_candidates(
        domain, candidates=candidates, evaluate=exact_test_callback,
        objective=StressObjective(kind="reverse_min_severity", loss_target=15000.),
    )
    assert reverse.target_reached and reverse.selected.candidate_id == "s2"
    assert reverse.selected.severity == pytest.approx(200./350.)
    missing = search_stress_candidates(
        domain, candidates=candidates, evaluate=exact_test_callback,
        objective=StressObjective(kind="reverse_min_severity", loss_target=50000.),
    )
    assert missing.target_reached is False and missing.selected is None


def test_fail_outside_domain_before_any_exact_pricing_and_budget_guard():
    book, market, keys = _market()
    domain = StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules())
    valid = StressCandidate("base", (0.,) * len(keys))
    invalid = StressCandidate("invalid", (999.,) * len(keys))
    calls = []

    def callback(values):
        calls.append(values)
        return ScenarioValuation(0., "test")

    for candidates, limit in (((valid, invalid), 2), ((valid, valid), 2), ((valid, invalid), 1)):
        with pytest.raises(ValueError):
            search_stress_candidates(domain, candidates=candidates, evaluate=callback, max_candidates=limit)
    assert not calls
    with pytest.raises(ValueError):
        StressCandidate("masked", np.ma.array(np.ones(len(keys)), mask=False))
    with pytest.raises(ValueError):
        StressCandidate("boolean", [True] * len(keys))


def _prepare(source):
    source = dict(source)
    source["market_inputs"] = source.pop("market")
    return prepare_batched_stress_market(**source)


def test_native_plan_stress_matches_independent_ql_book_repricing():
    source = _source()
    prepared = _prepare(source)
    domain = StressDomain.from_portfolio(
        portfolio=source["portfolio"], market=prepared.market,
        limits=[RatesLimit(move=BasisPoints(-150, 150)), FxLimit(move=Percent(-10, 10))],
    )
    assert domain.market.risk_axis == prepared.plan.risk_axis
    assert domain.market.pricing_plan_identity == prepared.plan.identity
    assert domain.market.dependency_mode == "compiled_native_exact_plan"

    candidates = tuple(
        StressCandidate(candidate_id=f"stress-{i}", coordinates=tuple(
            fx_move if key.kind == "FX_SPOT" else rate_move for key in domain.factor_keys))
        for i, (rate_move, fx_move) in enumerate(((0., 0.), (20., 3.), (-35., -5.)))
    )
    result = search_batched_stress_candidates(domain, prepared=prepared, candidates=candidates)
    base = np.sum(_oracle(source, prepared.plan, prepared.plan.base_values))
    assert result.base.npv == pytest.approx(base, abs=1e-7, rel=1e-12)
    losses = []
    for evaluation, candidate in zip(result.evaluations, candidates, strict=True):
        levels = domain.scenario_values(candidate.coordinates)
        ordered = tuple(levels[key] for key in domain.factor_keys)
        independent = np.sum(_oracle(source, prepared.plan, ordered))
        assert evaluation.valuation.npv == pytest.approx(independent, abs=1e-7, rel=1e-12)
        assert evaluation.loss == pytest.approx(base-independent, abs=1e-7, rel=1e-12)
        losses.append(base-independent)
    assert result.selected_candidate_id == candidates[int(np.argmax(losses))].candidate_id
    assert result.evaluation_mode == "native_compiled_exact_plan"
    with pytest.raises(ValueError, match="authenticated"):
        search_stress_candidates(domain, candidates=candidates, evaluate=prepared.plan.evaluate_absolute)
    with pytest.raises(ValueError, match="authenticated"):
        search_stress_candidates(domain, candidates=candidates,
                                 evaluate=partial(prepared.plan.evaluate_absolute))
    changed = dict(source)
    target = changed["portfolio"].trades[0]
    amended = replace(target, bought_amount=target.bought_amount*1.01)
    changed["portfolio"] = Portfolio((amended, *changed["portfolio"].trades[1:]))
    other = _prepare(changed)
    with pytest.raises(ValueError, match="prepared valuation source"):
        search_batched_stress_candidates(domain, prepared=other, candidates=candidates)


def test_flat_normal_optionlet_moves_use_same_existing_exact_plan():
    _, source = mixed_source()
    prepared = _prepare(source)
    domain = StressDomain.from_portfolio(
        portfolio=source["portfolio"], market=prepared.market,
        limits=[
            RatesLimit(move=BasisPoints(-100,100)),
            FxLimit(move=Percent(-10,10)),
            VolatilityLimit(kind="OPTIONLET_VOLATILITY", move=BasisPoints(-2, 2)),
        ],
    )
    movement = tuple(2. if key.kind == "OPTIONLET_VOLATILITY" else 0. for key in domain.factor_keys)
    result = search_batched_stress_candidates(
        domain, prepared=prepared, candidates=(StressCandidate("normal-vol", movement),))
    key = next(key for key in domain.factor_keys if key.kind == "OPTIONLET_VOLATILITY")
    levels = result.selected.physical_values
    assert levels[key] == pytest.approx(domain.base_values[key]+2.e-4)
    direct = prepared.plan.evaluate_absolute(levels)
    assert result.selected.valuation == direct
