from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot import run
from ingot.aad_lgm import prepare_lgm_xva, evaluate_lgm_xva
from ingot.aad_mpor_xva import prepare_mpor_xva, evaluate_mpor_xva
from ingot.aad_collateral import build_frozen_mpor_tape, replay_frozen_mpor
from ingot.collateral import (CsaTerms, CloseoutSchedule, GapCashflowAccumulationFactors,
    MarginEventSchedule, PaidCashflowLedger, accumulate_gap_cashflows,
    collateralized_closeout_paths)
from ingot.exposure.closeout import (DefaultProbabilityIncrements, deflate_closeout_paths,
                                      integrate_closeout_credit)
from ingot.exposure.kernels import NumerairePaths
from ingot.numerical.backend import NumericalBackend
from ingot.scenario_identity import ScenarioIdentity

from tests.unit.numerical.test_lgm_xva_aad import request, bumped_request


def native_inputs(req):
    native = run(req)
    sim = native.simulation
    dates, identity = sim.grid.calendar_dates, sim.identity
    # Both intervals finish before the first contractual coupon payment.
    defaults = (date(2024, 5, 1), date(2024, 6, 1))
    closes = (date(2024, 5, 2), date(2024, 6, 2))
    margin = MarginEventSchedule(dates, (date(2024, 4, 2), defaults[0]))
    closeout = CloseoutSchedule(defaults, closes)
    terms = CsaTerms(currency="GBP", threshold_received=100., threshold_posted=250.,
                     minimum_transfer_amount=20., remuneration_rate=.03)
    nums = NumerairePaths(dates, tuple(map(tuple, sim.numeraires["GBP"].T)),
                          sim.identity.day_counter, identity.path_ids, identity)
    ledger = PaidCashflowLedger("empty", "net", (), (), (), "GBP", identity.path_ids, identity)
    factors = GapCashflowAccumulationFactors("empty", "no-payment", (), defaults, closes,
                                              ((), ()), "GBP", identity.path_ids, identity)
    gaps = accumulate_gap_cashflows(ledger, closeout, factors)
    cp = DefaultProbabilityIncrements(defaults, (.01, .02), "cp", "counterparty", identity)
    own = DefaultProbabilityIncrements(defaults, (.01, .015), "own", "own", identity)
    values = native.exposure.raw_cube.marks.array.sum(axis=0).T.copy()
    raw = collateralized_closeout_paths(dates, values, margin, closeout, terms,
                                         gap_cashflows=gaps, identity=identity, netting_set="net")
    deflated = deflate_closeout_paths(raw, nums, cp, own)
    credit = integrate_closeout_credit(deflated, counterparty_recovery=.4, own_recovery=.3)
    return native, values, margin, closeout, terms, gaps, nums, cp, own, raw, credit


def test_native_crn_swap_mpor_objective_and_stable_curve_bumps():
    torch = pytest.importorskip("torch")
    req = request(pair=True)
    extra = (date(2024, 5, 1), date(2024, 5, 2), date(2024, 6, 1), date(2024, 6, 2))
    req = replace(req, scenario=replace(req.scenario, observation_dates=tuple(sorted(
        set(req.scenario.observation_dates + extra)))))
    plan = prepare_lgm_xva(req)
    native, values, margin, closeout, terms, gap, nums, cp, own, raw, credit = native_inputs(req)
    frozen = prepare_mpor_xva(values, margin, closeout, terms, gap=gap, numeraires=nums,
                               cp_pd=cp, own_pd=own, cp_recovery=.4, own_recovery=.3)
    ops = NumericalBackend.torch()
    z = ops.array(plan.zero_rates, requires_grad=True)
    marks = evaluate_lgm_xva(plan, backend=ops, zero_rates=z)
    result = evaluate_mpor_xva(marks.raw_marks.sum(dim=0).T, frozen, backend=ops,
                                numeraire_values=marks.numeraires.T)
    np.testing.assert_allclose(result.raw_exposure.detach().numpy(), raw.raw_exposure, atol=1e-7)
    np.testing.assert_allclose(result.frozen_collateral.detach().numpy(), raw.frozen_collateral, atol=1e-7)
    assert result.cva.item() == pytest.approx(credit.cva, abs=1e-7)
    assert result.dva.item() == pytest.approx(credit.dva, abs=1e-7)
    assert credit.cva > 0 and credit.dva > 0
    gradients = np.stack([torch.autograd.grad(v, z, retain_graph=(i==0))[0].detach().numpy()
                          for i,v in enumerate((result.cva, result.dva))])
    def branches(p):
        return tuple((t.target_modes, t.transfer_active, t.transfer_due_indices)
                     for t in p.tape.collateral_tapes)
    for i,key in enumerate(plan.risk_axis.keys):
        estimates=[]
        for h in (1e-7, 1e-8):
            objectives=[]
            for direction in (-1., 1.):
                shifted = native_inputs(bumped_request(req, plan, key, direction*h))
                new_native, v, m, c, t, g, n, cp_, own_, raw_, credit_ = shifted
                np.testing.assert_array_equal(new_native.simulation.rate_states["GBP"],
                                              native.simulation.rate_states["GBP"])
                shifted_tape = prepare_mpor_xva(v, m, c, t, gap=g, numeraires=n,
                    cp_pd=cp_, own_pd=own_, cp_recovery=.4, own_recovery=.3)
                assert branches(shifted_tape) == branches(frozen)
                np.testing.assert_array_equal(np.sign(raw_.raw_exposure), np.sign(raw.raw_exposure))
                objectives.append(np.array([credit_.cva, credit_.dva]))
            estimates.append((objectives[1]-objectives[0])/(2*h))
        for fd in estimates:
            np.testing.assert_allclose(gradients[:,i] * 1e-4, fd * 1e-4, atol=2e-6, rtol=2e-5)


def test_native_gap_accumulation_and_credit_objective_remain_graph_bearing():
    torch = pytest.importorskip("torch")
    dates = tuple(date(2024, 1, i) for i in range(1, 5))
    identity = ScenarioIdentity("gap", "GBP", "GBP", "LGM", dates[0], "ACT/365", (1, 2))
    values = np.array([[0., 0.], [3., -3.], [4., -4.], [5., -5.]])
    margin = MarginEventSchedule(dates, (dates[1],))
    closeout = CloseoutSchedule((dates[2],), (dates[3],))
    terms = CsaTerms(currency="GBP", threshold_received=1., threshold_posted=1.)
    nums = NumerairePaths(dates, ((1., 1., 1., 2.), (1., 1., 1., 2.)),
                          identity.day_counter, identity.path_ids, identity)
    ledger = PaidCashflowLedger("payments", "net", ("coupon",), (dates[3],),
                                ((.5, -.5),), "GBP", identity.path_ids, identity)
    factors = GapCashflowAccumulationFactors("payments", "paid-at-closeout", ("coupon",),
                    closeout.default_dates, closeout.closeout_dates, (((1.,1.),),),
                    "GBP", identity.path_ids, identity)
    gap = accumulate_gap_cashflows(ledger, closeout, factors)
    cp = DefaultProbabilityIncrements(closeout.default_dates, (.1,), "cp", "counterparty", identity)
    own = DefaultProbabilityIncrements(closeout.default_dates, (.2,), "own", "own", identity)
    plan = prepare_mpor_xva(values, margin, closeout, terms, gap=gap, numeraires=nums,
                            cp_pd=cp, own_pd=own, cp_recovery=.4, own_recovery=.3)
    ops = NumericalBackend.torch()
    gap_graph = ops.array(gap.amounts, requires_grad=True)
    result = evaluate_mpor_xva(values, plan, backend=ops, gap_values=gap_graph)
    np.testing.assert_allclose(result.raw_exposure.detach().numpy(), [[3.5,-3.5]])
    cva_grad, = torch.autograd.grad(result.cva, gap_graph, retain_graph=True)
    dva_grad, = torch.autograd.grad(result.dva, gap_graph)
    np.testing.assert_allclose(cva_grad.detach().numpy(), [[.015,0.]])
    np.testing.assert_allclose(dva_grad.detach().numpy(), [[0.,-.035]])
    crossing = values.copy()
    crossing[-1,0] = 1.5  # 1.5 + .5 gap - 2 settled VM = 0
    with pytest.raises(ValueError, match="sign kink"):
        prepare_mpor_xva(crossing, margin, closeout, terms, gap=gap, numeraires=nums,
                          cp_pd=cp, own_pd=own, cp_recovery=.4, own_recovery=.3)


def test_near_offset_gap_keeps_native_zero_sign_and_refuses_credit_gradient():
    # Native evaluates (V + gap) - VM.  Here the gap is below one ulp
    # of V; subtracting VM first would manufacture a positive exposure.
    dates = tuple(date(2024, 1, i) for i in range(1, 4))
    identity = ScenarioIdentity("gap-rounding", "GBP", "GBP", "LGM", dates[0], "ACT/365", (1,))
    values = np.full((3, 1), 1e8, dtype=np.float64)
    margin = MarginEventSchedule(dates, ())
    closeout = CloseoutSchedule((dates[1],), (dates[2],))
    terms = CsaTerms(currency="GBP")
    nums = NumerairePaths(dates, ((1., 1., 1.),), identity.day_counter, identity.path_ids, identity)
    ledger = PaidCashflowLedger("payments", "net", ("coupon",), (dates[2],),
                                ((1e-9,),), "GBP", identity.path_ids, identity)
    factors = GapCashflowAccumulationFactors("payments", "paid-at-closeout", ("coupon",),
                    closeout.default_dates, closeout.closeout_dates, (((1.,),),),
                    "GBP", identity.path_ids, identity)
    gap = accumulate_gap_cashflows(ledger, closeout, factors)
    native = collateralized_closeout_paths(dates, values, margin, closeout, terms,
        gap_cashflows=gap, identity=identity, netting_set="net", initial_vm=1e8)
    assert native.raw_exposure == ((0.0,),)
    tape = build_frozen_mpor_tape(dates, values, margin, closeout, terms, initial_vm=1e8)
    graph = replay_frozen_mpor(values, tape, gap_cashflows=np.asarray(gap.amounts),
                               backend=NumericalBackend.numpy())
    np.testing.assert_array_equal(graph.raw_exposure, native.raw_exposure)
    cp = DefaultProbabilityIncrements(closeout.default_dates, (.1,), "cp", "counterparty", identity)
    own = DefaultProbabilityIncrements(closeout.default_dates, (.2,), "own", "own", identity)
    with pytest.raises(ValueError, match="sign kink"):
        prepare_mpor_xva(values, margin, closeout, terms, gap=gap, numeraires=nums,
                          cp_pd=cp, own_pd=own, cp_recovery=.4, own_recovery=.3, initial_vm=1e8)
