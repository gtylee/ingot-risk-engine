"""Quote-unit stochastic XVA projection is source and axis authenticated."""
from dataclasses import replace

import numpy as np
import pytest



def _result(plan):
    from ingot.aad_lgm import LgmXvaAadResult
    from ingot.domain.risk_objective import RiskObjective
    from ingot.numerical.backend import NumericalBackend
    from ingot.numerical.tensor_contracts import GradientResult

    backend = NumericalBackend.torch().identity
    gradients = tuple(GradientResult(
        RiskObjective(name, "currency_amount", "LGM", "frozen_market", "pathwise",
                      plan.selection.valuation_currency), plan.risk_axis, backend,
        tuple(float(i + 1) for i in range(len(plan.risk_axis.keys))))
        for name in ("lgm_initial_npv", "lgm_cva", "lgm_dva"))
    return LgmXvaAadResult(plan.identity, plan.scenario_identity, plan.dates,
        len(plan.path_ids), 1, tuple(dict.fromkeys(plan.assignments.netting_sets)),
        1.0, (2.0,), (3.0,),
        tuple(tuple(0.0 for _ in plan.dates) for _ in plan.assignments.netting_sets),
        tuple(tuple(0.0 for _ in plan.dates) for _ in plan.assignments.netting_sets),
        tuple(tuple(0.0 for _ in plan.dates) for _ in plan.assignments.netting_sets),
        tuple(tuple(0.0 for _ in plan.dates) for _ in plan.assignments.netting_sets),
        *gradients)


@pytest.mark.parametrize("currency", ["GBP"])
def test_stochastic_quote_bridge_aligns_physical_nodes_and_units(currency):
    pytest.importorskip("QuantLib")
    pytest.importorskip("torch")
    from ingot.aad_implicit import prepare_implicit_calibration_adjoint
    from ingot.aad_lgm import prepare_lgm_xva
    from ingot.aad_xva_quotes import project_lgm_xva_quote_risk
    from tests.unit.numerical.quote_calibration_fixtures import raw_request, DISCOUNT, PROJECTION
    from tests.unit.numerical.test_lgm_xva_aad import request as xva_request

    source = raw_request(currency)
    adjoint = prepare_implicit_calibration_adjoint(source.market,
                                                   curve_ids=(DISCOUNT, PROJECTION))
    built = replace(xva_request(currency), market=adjoint.plan.dated_market)
    plan = prepare_lgm_xva(built)
    result = _result(plan)
    projected = project_lgm_xva_quote_risk(plan, result, adjoint)
    assert projected.method == "implicit_calibration_adjoint"
    assert projected.quote_axis == adjoint.plan.quote_axis
    assert projected.quote_units == tuple(
        "currency_amount/decimal_rate" for _ in projected.quote_axis.definitions)
    assert np.max(projected.solve_residuals) < 1e-12
    assert projected.npv_delta_per_bp == pytest.approx(
        np.asarray(projected.npv_quote_values) * 1e-4)
    # Every selected node is mapped by definition, never by an array offset.
    assert not projected.unmapped_physical_keys


def test_stochastic_quote_bridge_preserves_oriented_fx_factors():
    from datetime import date
    from ingot.aad_xva_quotes import LgmXvaQuoteAadResult
    from ingot.domain.risk_objective import RiskAxis, RiskObjective
    from ingot.numerical.tensor_contracts import BackendIdentity, GradientResult
    from ingot.risk_factors.native_keys import native_quote_definition, native_zero_node_definition
    from ingot.risk_factors.types import RiskFactorDefinition, RiskFactorKey, QuoteKey
    from ingot.scenario_identity import ScenarioIdentity

    day = date(2024, 2, 29)
    node = native_zero_node_definition("discount", "GBP", date(2025, 2, 28))
    spot = RiskFactorDefinition(RiskFactorKey("FX_SPOT", "USD/GBP"), "spot", "quote_currency_per_base",
                                "GBP", "fx_spot", QuoteKey("USD/GBP"))
    physical = RiskAxis((node, spot))
    quote = RiskAxis((native_quote_definition("discount", "GBP", "1Y"),))
    backend = BackendIdentity("torch", "cpu")
    gradients = tuple(GradientResult(
        RiskObjective(name, "currency_amount", "LGM", "frozen_market", "pathwise", "GBP"),
        physical, backend, (10.0, -2.0))
        for name in ("lgm_initial_npv", "lgm_cva", "lgm_dva"))
    result = LgmXvaQuoteAadResult("a" * 64,
        ScenarioIdentity("run", "GBP", "GBP", "LGM", day, "ACT/365F", (0,)),
        1.0, 2.0, 3.0, *gradients, quote, (4.0,), (5.0,), (6.0,), ((0.0,),) * 3,
        (node.key,), ("b" * 64,), "c" * 64)
    assert result.unmapped_physical_keys == (spot.key,)
    assert result.physical_npv_values == (10.0, -2.0)
    assert result.npv_delta_per_bp == (4e-4,)



def _raw_cross_market(req):
    """Typed raw deposit and dependent swap-par helpers in both currencies."""
    from ingot import DepositQuote, NativeCurveRecipe
    from ingot.conventions.indices import make_index
    from tests.unit.numerical.quote_calibration_fixtures import raw_request

    templates = tuple(c for c in raw_request("GBP").market.curves
                      if isinstance(c, NativeCurveRecipe))
    curves = []
    for i, ccy in enumerate(req.model.currencies):
        index = next(leg.index for t in req.portfolio.trades if hasattr(t, "legs")
                     for leg in t.legs if leg.currency == ccy and leg.index)
        calendar = next(leg.calendar for t in req.portfolio.trades if hasattr(t, "legs")
                        for leg in t.legs if leg.currency == ccy)
        for template in templates:
            quotes = tuple(replace(quote, calendar=calendar, rate=quote.rate + .007 * i)
                if isinstance(quote, DepositQuote) else
                replace(quote, calendar=calendar, rate=quote.rate + .007 * i,
                        index_name=index, settlement_days=make_index(index).fixingDays())
                for quote in template.quotes)
            curve_id = f"{ccy}-{template.curve_id}"
            clock = next(c.day_count for c in req.market.curves if c.curve_id == curve_id)
            curves.append(replace(template, curve_id=curve_id, currency=ccy, day_count=clock,
                quotes=quotes, discount_curve_id=f"{ccy}-{template.discount_curve_id}"
                if template.discount_curve_id else None))
    return replace(req.market, curves=tuple(curves), provenance="independent typed raw multicurrency quotes")


def _rebootstrap_native(request, raw):
    from ingot.market.native_recipes import resolve_native_curves
    from ingot.native_cross_currency import run_cross_currency_lgm
    built, receipts = resolve_native_curves(raw)
    assert len(receipts) == len(raw.curves)
    dated = replace(raw, curves=tuple(built.values()))
    return run_cross_currency_lgm(replace(request, market=dated))


@pytest.mark.parametrize("reporting,alias", [("GBP", False), ("USD", True)])
def test_real_multicurrency_quote_and_oriented_spot_native_crn_bumps(reporting, alias):
    pytest.importorskip("torch")
    from ingot.aad_implicit import prepare_implicit_calibration_adjoint
    from ingot.aad_lgm_cross_currency import PreparedCrossCurrencyLgm
    from ingot.aad_xva_quotes import (differentiate_lgm_xva_implicit_quotes,
        resolved_lgm_xva_quote_market)
    from ingot.native_cross_currency import run_cross_currency_lgm
    from tests.unit.numerical.quote_calibration_fixtures import independent_bump
    from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request, _native_values, _signs

    request = cross_request(reporting)
    raw = _raw_cross_market(request)
    foreign = request.model.currencies[1]
    if alias:
        # Both model discount and projection refer to one physical source.
        projections = dict(request.market_configuration.projection_curves)
        foreign_index = next(k for k in projections if k.startswith(foreign))
        projections[foreign_index] = f"{foreign}-discount"
        request = replace(request, market_configuration=replace(request.market_configuration,
                                                               projection_curves=projections))
    adjoints = tuple(prepare_implicit_calibration_adjoint(raw, curve_ids=(
        f"{ccy}-discount" if alias and ccy == foreign else f"{ccy}-projection",))
        for ccy in request.model.currencies)
    dated = resolved_lgm_xva_quote_market(adjoints)
    request = replace(request, market=dated)
    plan = PreparedCrossCurrencyLgm(request, date_block_size=3)
    base_paths, base_ex, base_xva = _rebootstrap_native(request, raw)
    base = _native_values(base_ex, base_xva)
    base_signs = _signs(request, base_ex)
    assert np.array_equal(plan.rate_state(reporting), base_paths.rate_states[reporting])
    result = differentiate_lgm_xva_implicit_quotes(plan, adjoints, path_batch_size=17)
    np.testing.assert_allclose((result.npv, result.cva, result.dva), base, atol=1e-7, rtol=1e-12)
    assert len(result.quote_axis.keys) == (11 if alias else 14)
    assert result.unmapped_physical_keys == (request.spots[0].definition.key,)
    assert result.physical_axis.definitions[-1].unit == f"{reporting}_per_{foreign}"
    assert all(unit == "currency_amount/decimal_rate" for unit in result.quote_units)
    assert all(o.derivative_method == "implicit" for o in result.objectives)
    assert all(o.market_treatment == "rebuilt_market" for o in result.objectives)
    assert np.max(result.solve_residuals) < 1e-12
    grads = np.stack((result.npv_delta_per_bp, result.cva_delta_per_bp, result.dva_delta_per_bp))
    errors = []
    for i, key in enumerate(result.quote_axis.keys):
        # Independent raw quote mutation, a fresh QuantLib bootstrap and a
        # full native NumPy simulation/valuation for each side, not graph bumps.
        h = 1e-6
        sides = [_rebootstrap_native(request, independent_bump(raw, key, sign*h))
                 for sign in (1, -1)]
        for paths, ex, _ in sides:
            assert paths.path_ids == base_paths.path_ids
            assert paths.grid.calendar_dates == base_paths.grid.calendar_dates
            for ccy in plan.currencies:
                np.testing.assert_array_equal(paths.rate_states[ccy], base_paths.rate_states[ccy])
            for signs, expected in zip(_signs(request, ex), base_signs, strict=True):
                np.testing.assert_array_equal(signs, expected)
        fd = (_native_values(*sides[0][1:]) - _native_values(*sides[1][1:]))/(2*h)*1e-4
        np.testing.assert_allclose(grads[:, i], fd, atol=1e-5, rtol=2e-6)
        errors.append(np.abs(fd-grads[:, i]))
    # The direct spot coordinate is not multiplied by rate bp scaling and
    # keeps its quote/reporting units per one foreign currency unit.
    spot_key = request.spots[0].definition.key
    h = 1e-6
    sides = [run_cross_currency_lgm(replace(request, spots=(replace(request.spots[0],
                rate=request.spots[0].rate+sign*h),))) for sign in (1,-1)]
    for paths, ex, _ in sides:
        for ccy in plan.currencies:
            np.testing.assert_array_equal(paths.rate_states[ccy], base_paths.rate_states[ccy])
        for signs, expected in zip(_signs(request, ex), base_signs, strict=True):
            np.testing.assert_array_equal(signs, expected)
    fd = (_native_values(*sides[0][1:]) - _native_values(*sides[1][1:]))/(2*h)
    spots = (result.npv_spot_delta_per_unit, result.cva_spot_delta_per_unit, result.dva_spot_delta_per_unit)
    assert all(row[0][0] == spot_key for row in spots)
    spot_deltas = np.array([row[0][1] for row in spots])
    np.testing.assert_allclose(spot_deltas, fd, atol=1e-4, rtol=2e-6)
    print(f"{reporting} alias={alias}: {len(result.quote_axis.keys)} quotes; max abs/bp "
          f"{np.max(errors, axis=0).tolist()}; direct spot abs/unit {np.abs(fd-spot_deltas).tolist()}")
    # A different raw quote snapshot or a partial physical closure cannot be
    # silently accepted even if the trade book is otherwise unchanged.
    with pytest.raises(ValueError, match="not covered"):
        differentiate_lgm_xva_implicit_quotes(plan, adjoints[0])
    with pytest.raises(ValueError, match="overlap"):
        differentiate_lgm_xva_implicit_quotes(plan, (adjoints[0], adjoints[0]))


def test_real_unpriced_upstream_curve_dependency_is_in_quote_risk():
    pytest.importorskip("torch")
    from ingot.aad_implicit import prepare_implicit_calibration_adjoint
    from ingot.aad_xva_quotes import differentiate_lgm_xva_implicit_quotes
    from ingot import run
    from tests.unit.numerical.quote_calibration_fixtures import raw_request, independent_bump, PROJECTION, DISCOUNT
    from tests.unit.numerical.test_lgm_xva_aad import request, native_values

    source = raw_request("GBP", extra_trade_discount=True)
    req = request("GBP")
    req = replace(req, market=source.market, market_configuration=source.market_configuration,
                  model=replace(req.model, model_discount_curves={"GBP": "trade-discount"}))
    adjoint = prepare_implicit_calibration_adjoint(source.market, curve_ids=(PROJECTION,))
    result = differentiate_lgm_xva_implicit_quotes(req, adjoint, path_batch_size=17)
    assert all(k.qualifier == "trade-discount" for k in result.unmapped_physical_keys)
    assert DISCOUNT not in {k.qualifier for k in result.physical_axis.keys}
    assert DISCOUNT in {k.qualifier for k in result.quote_axis.keys}
    key = next(k for k in result.quote_axis.keys if k.qualifier == DISCOUNT and k.coordinate_value("quote") == "3y")
    pos = result.quote_axis.keys.index(key)
    h = 1e-6
    values = [np.array(native_values(run(replace(req, market=independent_bump(source.market, key, s*h)))))
              for s in (1, -1)]
    expected = (values[0]-values[1])/(2*h)*1e-4
    got = np.array([result.npv_delta_per_bp[pos],result.cva_delta_per_bp[pos],result.dva_delta_per_bp[pos]])
    assert abs(got[0]) > .01
    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=2e-6)


def test_quote_projection_rejects_stale_raw_source_and_unsupported_helper():
    pytest.importorskip("torch")
    from ingot.aad_implicit import prepare_implicit_calibration_adjoint
    from ingot.aad_lgm import prepare_lgm_xva
    from ingot.aad_xva_quotes import (project_lgm_xva_quote_risk, differentiate_lgm_xva_implicit_quotes)
    from ingot import NativeCurveRecipe
    from tests.unit.numerical.quote_calibration_fixtures import raw_request, independent_bump, PROJECTION
    from tests.unit.numerical.test_lgm_xva_aad import request

    source = raw_request()
    req = replace(request(), market=source.market)
    adjoint = prepare_implicit_calibration_adjoint(source.market, curve_ids=(PROJECTION,))
    plan = prepare_lgm_xva(replace(req, market=adjoint.plan.dated_market))
    result = _result(plan)
    changed = independent_bump(source.market, adjoint.plan.quote_axis.keys[0], 1e-4)
    stale = prepare_implicit_calibration_adjoint(changed, curve_ids=(PROJECTION,))
    with pytest.raises(ValueError, match="curve source differs"):
        project_lgm_xva_quote_risk(plan, result, stale)
    with pytest.raises(ValueError, match="raw request market differs"):
        differentiate_lgm_xva_implicit_quotes(req, stale)
    with pytest.raises(ValueError, match="exact completed LGM result"):
        project_lgm_xva_quote_risk(plan, replace(result, plan_identity="0" * 64), adjoint)
    good = project_lgm_xva_quote_risk(plan, result, adjoint)
    assert good.raw_market_identity == adjoint.plan.source_identity
    assert good.calibration_adjoint_identities == (adjoint.identity,)
    with pytest.raises(ValueError, match="calibration adjoint identities"):
        replace(good, calibration_adjoint_identities=())
    # Native curve recipes accept only supported helper contracts; there is
    # no implicit sensitivity fallback for an unknown calibration equation.
    with pytest.raises(ValueError, match="typed deposit or swap quotes"):
        NativeCurveRecipe("unsupported", "GBP", (object(),))
