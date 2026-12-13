"""Independent native CCS primal and fixed-model physical risk proof."""
from dataclasses import replace
import csv
import os

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
    build_exposure_ccs_fx_calibration_inputs,
    fit_exposure_ccs_fx_basket,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs,
    fit_exposure_ccs_ir_basket,
)
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.exposure_ccs_xva_source import (
    build_selected_ccs_credit,
    source_netting_contract,
)
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import (
    ExposureCCSLgmRun,
    _resolve_exposure_ccs_model_market,
)
from ingot.adapters.scenario_inputs.exposure_swap_path_marks import _build_ccs_bindings
from ingot.adapters.scenario_inputs.ore_exposure_lgm_market import build_ore_lgm_scenario_market
from ingot.adapters.scenario_inputs.ore_exposure_paths import generate_ore_exposure_paths
from ingot.exposure.kernels import (
    CreditInputs,
    TradeMarkCube,
    aggregate_exposures,
    compute_cva_dva,
    deflate_marks,
    numeraire_paths_from_scenario,
)
from ingot.scenario_pricing.ccs_lgm import price_ccs_lgm_marks
from ingot.scenario_pricing.ccs_lgm_shift_graph import (
    OreFrozenCcsGraphPlan,
    evaluate_frozen_ccs_graph_block,
)
from ingot.scenario_pricing.ccs_lgm_torch import price_torch_ccs_lgm_marks
from ingot.scenario_pricing.ore_torch_frozen_shift import (
    OreFrozenShiftPlan, OreTorchFrozenShiftMarket,
)
from ingot.scenario_pricing.ore_torch_market import OreTorchScenarioMarket

from .cases import _execute, _raw_hashes, original_sources
from .gross_offset_cases import stage_stress

pytestmark = pytest.mark.skipif(
    os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="CCS physical AAD proof uses pinned native source and oracle",
)


def _source_run(case):
    assembly = assemble_exposure_market(case / "Input/ore.xml")
    book = source_netting_contract(assembly)
    calibration = assembly.ccs_calibration_market
    ir = build_exposure_ccs_ir_calibration_inputs(
        market=calibration, role=assembly.roles["lgmcalibration"].selector,
        source_files=assembly.source_files,
    )
    ir_fits = {key: fit_exposure_ccs_ir_basket(basket) for key, basket in ir.baskets.items()}
    fx = build_exposure_ccs_fx_calibration_inputs(
        market=calibration, source_files=assembly.source_files, ir_inputs=ir, ir_results=ir_fits,
    )
    fx_fits = {key: fit_exposure_ccs_fx_basket(basket, max_sigma=.5)
               for key, basket in fx.baskets.items()}
    source, selected = _resolve_exposure_ccs_model_market(assembly, ir, ir_fits, fx_fits)

    def make_run(scenario_market):
        generated = generate_ore_exposure_paths(source, scenario_market)
        return ExposureCCSLgmRun(
            generated, build_ore_lgm_scenario_market(source, scenario_market, generated)
        )

    run = make_run(selected)
    bindings = _build_ccs_bindings(assembly, run, book.book.cross_currency)
    physical = OreFrozenShiftPlan(run.pricing_market)
    dates = run.pricing_market.paths.grid.calendar_dates
    counterparties = {contract.netting_set: contract.counterparty
                      for contract in bindings.book.contracts}
    survival, recovery, refs, provenance = build_selected_ccs_credit(
        assembly, tuple(sorted(set(counterparties.values()))), dates, market_role="pricing",
    )
    credits = tuple(
        (net, CreditInputs(
            dates, survival[refs[cp]], (1.,) * len(dates), recovery[refs[cp]], 0.,
            run.pricing_market.paths.grid.model_clock, provenance,
        ))
        for net, cp in sorted(counterparties.items())
    )
    plan = OreFrozenCcsGraphPlan(bindings, physical, credits)
    return plan, source, selected, make_run


def _independent_numpy(plan, source, selected, make_run, values):
    """Fresh QL curves, native moving-tenor paths and native NumPy marks."""
    physical = plan.shifts
    shifts = dict(zip(physical.curve_references, values))
    shifted = {}

    def curve(reference, term_structure):
        shift = shifts.get(reference, 0.)
        if not shift:
            return term_structure
        if reference not in shifted:
            replacement = ql.ZeroSpreadedTermStructure(
                ql.YieldTermStructureHandle(term_structure),
                ql.QuoteHandle(ql.SimpleQuote(shift)), ql.Continuous, ql.NoFrequency,
            )
            if term_structure.allowsExtrapolation():
                replacement.enableExtrapolation()
            shifted[reference] = replacement
        return shifted[reference]

    new_spots = dict(selected.fx_spots)
    for binding in source.fx_spot_bindings:
        i = physical.factor_ids.index(("modeled_fx_spot", binding.model_pair))
        new_spots[binding.source_reference] = (
            1. / values[i] if binding.invert_source_quote else values[i]
        )
    market_inputs = replace(
        selected,
        discount_curves={ref: curve(ref, c) for ref, c in selected.discount_curves.items()},
        forward_curves={ref: curve(ref, c) for ref, c in selected.forward_curves.items()},
        fx_spots=new_spots,
    )
    run = make_run(market_inputs)
    market = run.pricing_market
    for currency in market.spec.currencies:
        np.testing.assert_array_equal(
            market.paths.rate_states[currency], physical.source_market.paths.rate_states[currency],
        )
    marks = price_ccs_lgm_marks(replace(plan.bindings, market=market))
    paths = market.paths
    cube = TradeMarkCube(
        plan.assignments.trade_ids, plan.dates,
        np.stack([marks.marks[tid].T for tid in plan.assignments.trade_ids]),
        paths.base_currency, paths.grid.model_clock, paths.path_ids, paths.identity,
    )
    discounted = deflate_marks(cube, numeraire_paths_from_scenario(paths, paths.measure_currency))
    profiles = aggregate_exposures(discounted, plan.assignments, quantile=.95)
    cva = sum(compute_cva_dva(profile, dict(plan.credits)[ns]).cva
              for ns, profile in profiles.items())
    initial = sum(float(v[0, 0]) for v in marks.marks.values())
    return np.array([initial, cva])


def _graph_result(torch, plan, *, date_step, path_step):
    factors = torch.tensor(plan.shifts.base_values, dtype=torch.float64, requires_grad=True)
    grad_npv, grad_cva = torch.zeros_like(factors), torch.zeros_like(factors)
    npv = cva = 0.
    for date_start in range(0, len(plan.dates), date_step):
        for path_start in range(0, len(plan.path_ids), path_step):
            block = evaluate_frozen_ccs_graph_block(
                plan, factors=factors, date_start=date_start,
                date_stop=min(date_start + date_step, len(plan.dates)),
                path_start=path_start, path_stop=min(path_start + path_step, len(plan.path_ids)),
            )
            npv += float(block.npv.detach())
            cva += float(block.cva.sum().detach())
            if block.npv.requires_grad:
                grad_npv += torch.autograd.grad(
                    block.npv, factors, retain_graph=block.cva.requires_grad
                )[0]
            if block.cva.requires_grad:
                grad_cva += torch.autograd.grad(block.cva.sum(), factors)[0]
            del block
    return np.array([npv, cva]), np.array([grad_npv.tolist(), grad_cva.tolist()])


def test_frozen_ccs_aad_matches_independent_crn_bumps(original_sources, tmp_path):
    torch = pytest.importorskip("torch")
    case, _ = stage_stress(
        original_sources, tmp_path / "ingot", samples=16, subset="swaps",
        active_csa=False, grid="242,1M", large_reports=False,
    )
    plan, source, selected, make_run = _source_run(case)
    physical = plan.shifts
    assert len(plan.assignments.trade_ids) == 24
    assert len(set(plan.assignments.netting_sets)) == 5
    assert len(plan.dates) == 243
    assert len(physical.factor_ids) == len(set(physical.factor_ids)) == 16
    source_hashes = _raw_hashes(case)
    value, gradients = _graph_result(torch, plan, date_step=12, path_step=len(plan.path_ids))
    baseline = _independent_numpy(plan, source, selected, make_run, physical.base_values)
    np.testing.assert_allclose(value, baseline, rtol=1e-11, atol=1e-6)

    # Independently regenerate the same CRN stream for three distinct physical
    # risk axes. Two finite steps test local smoothness, not fitted corrections.
    model_references = dict(physical.model_references)
    discount = model_references[physical.source_market.measure_currency]
    projection = next(ref for ref in physical.curve_references
                      if ref not in model_references.values())
    for key in (("continuous_zero_shift", discount), ("continuous_zero_shift", projection),
                ("modeled_fx_spot", physical.spot_pairs[0])):
        i = physical.factor_ids.index(key)
        scale = physical.base_values[i] if key[0] == "modeled_fx_spot" else 1.
        slopes = []
        for step in (1e-5, 5e-6):
            h = step * scale
            low, high = list(physical.base_values), list(physical.base_values)
            low[i] -= h
            high[i] += h
            slopes.append((_independent_numpy(plan, source, selected, make_run, high)
                           - _independent_numpy(plan, source, selected, make_run, low)) / (2 * h))
        np.testing.assert_allclose(gradients[:, i], slopes[1], rtol=3e-5, atol=.25)
        np.testing.assert_allclose(slopes[0], slopes[1], rtol=3e-5, atol=.25)

    # Recombine exactly the same path/date objective with different global-N
    # slabs, including a non-divisible final path batch.
    split_value, split_gradients = _graph_result(torch, plan, date_step=24, path_step=7)
    np.testing.assert_allclose(split_value, value, rtol=1e-11, atol=1e-6)
    np.testing.assert_allclose(split_gradients, gradients, rtol=1e-10, atol=1e-5)
    factors = torch.tensor(physical.base_values, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="workspace"):
        evaluate_frozen_ccs_graph_block(
            plan, factors=factors, date_start=0, date_stop=12, path_start=0,
            path_stop=len(plan.path_ids), graph_workspace_bytes=1,
        )
    with pytest.raises(ValueError, match="factor vector"):
        evaluate_frozen_ccs_graph_block(
            plan, factors=factors[:-1], date_start=0, date_stop=1,
            path_start=0, path_stop=1,
        )
    assert _raw_hashes(case) == source_hashes

    # Review reproducer: a readonly owning ndarray previously permitted
    # re-enabling writes and altered a foreign conditional bond at the
    # exact same plan identity. Every path family now owns immutable bytes.
    identity = physical.identity
    market = physical.source_market
    foreign = market.spec.currencies[1]
    date, maturity = plan.dates[1], plan.dates[12]
    baseline = OreTorchFrozenShiftMarket(physical, factors).conditional_bond(
        foreign, date, maturity
    ).detach()
    for arrays in (market.paths.rate_states, market.paths.fx_spots, market.paths.numeraires):
        key = next(iter(arrays))
        exposed = arrays[key]
        with pytest.raises(ValueError):
            exposed.setflags(write=True)
        exposed.shape = (exposed.size,)
        assert arrays[key].shape == (len(plan.dates), len(plan.path_ids))

    # Mutating live QuantLib term structures or scalar caches after plan
    # construction must neither change existing frozen economics nor allow
    # a new plan to inherit an unchanged scenario discount receipt.
    model_curve = dict(market.spec.rate_curves)[foreign]
    live_curve = model_curve.term_structure
    try:
        model_curve._curve = ql.FlatForward(
            live_curve.referenceDate(), .15, live_curve.dayCounter()
        )
        model_curve._curve.enableExtrapolation()
        market._moving_curve._recipes.clear()
        frozen = OreTorchFrozenShiftMarket(physical, factors).conditional_bond(
            foreign, date, maturity
        ).detach()
        torch.testing.assert_close(frozen, baseline, rtol=0., atol=0.)
        assert physical.identity == identity
        with pytest.raises(ValueError, match="source curve geometry changed|source curve values changed"):
            OreFrozenShiftPlan(market)
    finally:
        model_curve._curve = live_curve


def test_torch_ccs_primal_matches_fresh_native_cube(original_sources, tmp_path):
    pytest.importorskip("torch")
    kwargs = dict(samples=16, subset="swaps", active_csa=False, grid="242,1M")
    case, _ = stage_stress(original_sources, tmp_path / "ingot", **kwargs)
    native, _ = stage_stress(original_sources, tmp_path / "native", **kwargs)
    assert _raw_hashes(case) == _raw_hashes(native)
    plan, _, _, _ = _source_run(case)
    market = plan.bindings.market
    torch_marks = price_torch_ccs_lgm_marks(plan.bindings, OreTorchScenarioMarket(market))
    numpy_marks = price_ccs_lgm_marks(plan.bindings)
    assert torch_marks.identity == numpy_marks.identity
    assert torch_marks.source_sha256 == numpy_marks.source_sha256
    for trade in plan.assignments.trade_ids:
        np.testing.assert_allclose(torch_marks.marks[trade], numpy_marks.marks[trade],
                                   rtol=1e-11, atol=1e-6)
    published = torch_marks.deflated(market)
    result = _execute(native, native=True)
    assert result.returncode == 0, result.stdout + result.stderr
    count = 0
    with (native / "Output/rawcube.csv").open() as reference:
        for row in csv.DictReader(reference):
            trade = row["#Id"]
            if trade not in published:
                continue
            date, sample = int(row["DateIndex"]), max(int(row["Sample"]) - 1, 0)
            expected = float(row["Value"])
            got = float(np.float32(published[trade][date, sample]))
            # Native writes float32 cube marks using finite decimal precision.
            assert abs(expected - got) <= abs(float(np.spacing(np.float32(expected)))) + .000101
            count += 1
    assert count == len(plan.assignments.trade_ids) * (1 + (len(plan.dates) - 1) * len(plan.path_ids))
