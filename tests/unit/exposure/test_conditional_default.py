"""Independent legal-net, paid-gap and frozen-VM conditional stress proofs."""
from dataclasses import replace
from datetime import date

import pytest

from ingot.collateral import (
    CsaTerms, GapCashflowAccumulationFactors, MarginEventSchedule, PaidCashflowLedger,
)
from ingot.exposure.conditional_default import (
    ConditionalDefaultNettingTerms, ConditionalPathWeights, ConditionalStressMarket,
    NamedDefaultStressRequest, run_named_default_stress,
)
from ingot.exposure.kernels import NumerairePaths, TradeMarkCube, deflate_marks
from ingot.exposure.native import CounterpartyMarkAssignment
from ingot.scenario_identity import ScenarioIdentity


DATES = tuple(date(2025, 1, day) for day in range(1, 8))
IDENTITY = ScenarioIdentity("explicit-stress", "USD", "USD", "conditional_stress",
                            DATES[0], "ACT/365", ("up", "down"))


def _raw(trade_ids, rows, *, identity=IDENTITY):
    return TradeMarkCube(trade_ids, DATES, rows, "USD", "ACT/365",
                         identity.path_ids, identity)


def _numeraire(identity=IDENTITY):
    return NumerairePaths(DATES, ((1., 2., 1., 1.5, 1., 2., 3.),
                                  (1., 4., 1., 3., 1., 4., 3.)),
                          "ACT/365", identity.path_ids, identity)


def _assignment(trade, net, cp="Dealer A"):
    return CounterpartyMarkAssignment(trade_id=trade, netting_set=net, counterparty=cp)


def _inactive(net):
    return ConditionalDefaultNettingTerms(netting_set=net, provenance="synthetic no CSA")


def _request():
    # Legal net B cannot offset positive loss in legal net A.
    raw = _raw(("long", "short", "trade-B", "trade-C"), (
        ((0, 150, 0, 0, 0, 0, 0), (0, -100, 0, 0, 0, 0, 0)),
        ((0, -50, 0, 0, 0, 0, 0), (0, 20, 0, 0, 0, 0, 0)),
        ((0, -150, 0, 0, 0, 0, 0), (0, 40, 0, 0, 0, 0, 0)),
        ((0, 20000, 0, 0, 0, 0, 0), (0, 20000, 0, 0, 0, 0, 0)),
    ))
    market = ConditionalStressMarket(
        shock_id="explicit shock", source_provenance="hand-derived independent raw remaining PVs",
        repriced_marks=raw, numeraires=_numeraire(),
    )
    return NamedDefaultStressRequest(
        counterparty="Dealer A", default_date=DATES[1], closeout_date=DATES[1],
        market=market, assignments=(_assignment("long", "A"), _assignment("short", "A"),
                                    _assignment("trade-B", "B"), _assignment("trade-C", "C", "Dealer B")),
        netting_terms=(_inactive("A"), _inactive("B")), lgd=.6,
    )


def test_net_before_positive_part_and_never_offset_separate_legal_sets():
    request = _request()
    result = run_named_default_stress(request)
    assert tuple(result.by_netting_set) == ("A", "B")
    a, b = result.by_netting_set.values()
    assert a.trade_ids == ("long", "short")
    assert a.raw_closeout.raw_exposure == ((100., -80.),)
    assert b.raw_closeout.raw_exposure == ((-150., 40.),)
    assert a.raw_closeout.gap_included_payment_ids == ((),)
    assert result.loss_at_closeout == (60., 24.)
    assert result.deflated_loss == (30., 6.)
    assert result.conditional_expected_loss_at_closeout == 42.
    assert result.conditional_expected_deflated_loss == 18.
    assert result.result_basis == "named_default_conditional_stress_not_cva"
    assert result.market_receipt == request.market.receipt
    assert result.market_receipt.repriced_marks_fingerprint == request.market.repriced_marks.marks.payload_fingerprint
    assert run_named_default_stress(request) == result


def test_explicit_conditional_weights_and_zero_lgd():
    weights = ConditionalPathWeights(identity=IDENTITY, path_ids=IDENTITY.path_ids,
                                     weights=(.25, .75), provenance="hypothetical weights")
    request = replace(_request(), path_weights=weights)
    result = run_named_default_stress(request)
    assert result.conditional_expected_loss_at_closeout == 33.
    assert result.conditional_expected_deflated_loss == 12.
    assert run_named_default_stress(replace(request, lgd=0.)).loss_at_closeout == (0., 0.)


def _active_request():
    # Pre-default D2/D3 marks determine VM, not the revised shock cube.
    raw = _raw(("t1", "t2"), (
        ((1000, 1000, 1000, 1000, 1000, 200, 1000),
         (1000, 1000, 1000, 1000, 1000, -150, 1000)),
        ((0, 0, 0, 0, 0, -80, 0), (0, 0, 0, 0, 0, 110, 0)),
    ))
    prior = _raw(("t1", "t2"), (
        ((0, 150, 190, 0, 0, 0, 0), (0, -100, -70, 0, 0, 0, 0)),
        ((0, -50, -50, 0, 0, 0, 0), (0, 50, 50, 0, 0, 0, 0)),
    ))
    market = ConditionalStressMarket(
        shock_id="default jump", source_provenance="hand stressed marks",
        repriced_marks=raw, numeraires=_numeraire(), pre_default_marks=prior,
        pre_default_provenance="known unshocked path marks before default",
    )
    ledger = PaidCashflowLedger(
        ledger_id="paid-A", netting_set="A", payment_ids=("default", "inside", "closeout", "late"),
        payment_dates=DATES[3:], amounts=((1000, 1000), (4, -5), (2, -1), (1000, 1000)),
        currency="USD", path_ids=IDENTITY.path_ids, identity=IDENTITY,
    )
    factors = GapCashflowAccumulationFactors(
        ledger_id=ledger.ledger_id, policy_id="explicit carry", payment_ids=ledger.payment_ids,
        default_dates=(DATES[3],), closeout_dates=(DATES[5],),
        factors=(((1., 1.), (2., 2.), (1., 1.), (1., 1.)),),
        currency="USD", path_ids=IDENTITY.path_ids, identity=IDENTITY,
    )
    terms = ConditionalDefaultNettingTerms(
        netting_set="A", provenance="synthetic CSA",
        csa_terms=CsaTerms(currency="USD", threshold_received=10., threshold_posted=10.,
                           settlement_lag_days=2, remuneration_rate=.365),
        margin_schedule=MarginEventSchedule(DATES, DATES[1:5]),
        paid_cashflows=ledger, gap_accumulation=factors,
    )
    return NamedDefaultStressRequest(
        counterparty="Dealer A", default_date=DATES[3], closeout_date=DATES[5],
        market=market, assignments=(_assignment("t1", "A"), _assignment("t2", "A")),
        netting_terms=(terms,), lgd=.6,
    )


def test_default_shock_preserves_unshocked_calls_settles_due_then_freezes_and_accounts_gap():
    result = run_named_default_stress(_active_request())
    net = result.by_netting_set["A"]
    # D2 call (90,-40) settles on D4 exactly before default.
    # D3 change (40,30) settles after default and is cancelled.
    frozen = (90. * 1.001**2, -40. * 1.001**2)
    # Gap interval (D4,D6] includes paid D5 carried by factor2 and D6 at par.
    signed = (120. + 10. - frozen[0], -40. - 11. - frozen[1])
    assert net.raw_closeout.frozen_collateral[0] == pytest.approx(frozen)
    assert net.raw_closeout.raw_exposure[0] == pytest.approx(signed)
    assert net.raw_closeout.gap_included_payment_ids == (("inside", "closeout"),)
    assert net.deflated_signed_closeout == pytest.approx((signed[0] / 2., signed[1] / 4.))
    assert result.loss_at_closeout == pytest.approx((.6 * signed[0], 0.))
    assert result.conditional_expected_deflated_loss == pytest.approx(.6 * signed[0] / 4.)


def test_reject_missing_unshocked_mark_source_and_implicit_gap():
    request = _active_request()
    no_prior = replace(request.market, pre_default_marks=None, pre_default_provenance=None)
    with pytest.raises(ValueError, match="unshocked mark paths"):
        replace(request, market=no_prior)
    no_gap = replace(request.netting_terms[0], paid_cashflows=None, gap_accumulation=None)
    with pytest.raises(ValueError, match="positive MPOR"):
        replace(request, netting_terms=(no_gap,))
    with pytest.raises(ValueError, match="inactive CSA"):
        replace(_inactive("A"), initial_vm=100.)


def test_reject_wrong_source_axes_ledger_identity_and_assignment():
    request = _request()
    other = replace(IDENTITY, run_id="foreign-source")
    with pytest.raises(ValueError, match="exact scenario/time"):
        replace(request.market, numeraires=_numeraire(other))
    wrong = _raw(request.market.repriced_marks.trade_ids, request.market.repriced_marks.marks.array,
                 identity=other)
    with pytest.raises(ValueError, match="unshocked pre-default marks"):
        replace(request.market, pre_default_marks=wrong, pre_default_provenance="different source")
    with pytest.raises(TypeError, match="raw TradeMarkCube"):
        replace(request.market, repriced_marks=deflate_marks(request.market.repriced_marks,
                                                           request.market.numeraires))
    with pytest.raises(ValueError, match="exact raw trade order"):
        replace(request, assignments=request.assignments[::-1])
    with pytest.raises(ValueError, match="mix counterparties"):
        replace(request, assignments=(request.assignments[0],
                                      replace(request.assignments[1], counterparty="Other"),
                                      *request.assignments[2:]))
    with pytest.raises(ValueError, match="exactly the named"):
        replace(request, netting_terms=(_inactive("C"), _inactive("A")))
    with pytest.raises(ValueError, match="ordered dates"):
        replace(request, closeout_date=date(2025, 1, 8))
    with pytest.raises(ValueError, match="LGD"):
        replace(request, lgd=1.01)
    active = _active_request()
    row = active.netting_terms[0]
    with pytest.raises(ValueError, match="gap ledger must match"):
        replace(active, netting_terms=(replace(row, paid_cashflows=replace(row.paid_cashflows, netting_set="B")),))
    with pytest.raises(ValueError, match="originating payment ledger"):
        run_named_default_stress(replace(active, netting_terms=(replace(
            row, gap_accumulation=replace(row.gap_accumulation, ledger_id="other")),)))


def test_reject_conditional_path_weight_mismatch():
    with pytest.raises(ValueError, match="sum to one"):
        ConditionalPathWeights(identity=IDENTITY, path_ids=IDENTITY.path_ids, weights=(.4, .1), provenance="bad")
    with pytest.raises(ValueError, match="exact scenario path order"):
        ConditionalPathWeights(identity=IDENTITY, path_ids=IDENTITY.path_ids[::-1],
                               weights=(.5, .5), provenance="bad order")
    other = replace(IDENTITY, run_id="other")
    weights = ConditionalPathWeights(identity=other, path_ids=other.path_ids, weights=(.5, .5), provenance="other")
    with pytest.raises(ValueError, match="exact stressed scenario identity"):
        replace(_request(), path_weights=weights)


def test_result_rejects_mutated_legal_net_source_deflation_or_aggregate():
    result = run_named_default_stress(_request())
    a = result.by_netting_set["A"]
    wrong = replace(a, deflated_loss=(30., 6.))
    with pytest.raises(ValueError, match="net loss disagrees"):
        replace(result, by_netting_set={**result.by_netting_set, "A": wrong})
    with pytest.raises(ValueError, match="legal net source"):
        replace(result, by_netting_set={"B": a})
    with pytest.raises(ValueError, match="must equal"):
        replace(result, conditional_expected_deflated_loss=999.)
    with pytest.raises(ValueError, match="net loss disagrees"):
        replace(result, closeout_numeraires=(2., 2.))


def test_block_mark_source_reuses_rows_without_dense_materialization(monkeypatch):
    from ingot.exposure.array_storage import BlockFloat64Array, Float64Array

    request = _active_request()
    expected = run_named_default_stress(request)

    def blocked(cube):
        rows = tuple(Float64Array.from_values(cube.marks.row(i).T,
                                              (len(cube.dates), len(cube.path_ids)),
                                              name="trade row")
                     for i in range(len(cube.trade_ids)))
        return replace(cube, marks=BlockFloat64Array.from_rows(rows, transpose_rows=True))

    def no_dense(_):
        raise AssertionError("stress should consume only selected immutable trade rows")

    raw = blocked(request.market.repriced_marks)
    prior = blocked(request.market.pre_default_marks)
    monkeypatch.setattr(BlockFloat64Array, "array", property(no_dense))
    actual = run_named_default_stress(replace(request, market=replace(
        request.market, repriced_marks=raw, pre_default_marks=prior)))
    assert actual == expected
