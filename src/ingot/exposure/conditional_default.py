"""Named-counterparty conditional default stress, not calibrated CVA.

Use supplied independently repriced *raw* reporting-currency marks on an
explicit conditional scenario axis. Net legal sets first, run existing
frozen-cash-VM and gap mechanics, then apply LGD to the positive signed
closeout on each path, deflating once at the actual closeout date. Neither a
hazard curve nor any default probability is inferred or required.

A shock at default may not rewrite earlier margin calls: active pre-default
calls require a separate unshocked raw mark cube on the exact same declared
path and date grid. This is an explicit scenario-input contract, not a
calibrated joint distribution of market and default.
"""
from __future__ import annotations

from math import fsum

from ingot.collateral import (
    CloseoutSchedule, CsaTerms, GapCashflowAccumulationFactors, MarginEventSchedule,
    PaidCashflowLedger, accumulate_gap_cashflows, collateralized_closeout_paths,
)
from ingot.collateral.adapter import _raw_netting_values
from ingot.exposure.closeout import deflate_closeout_values
from ingot.exposure.native import netting_assignments
from ingot.market_graph.cache import stable_digest
from .conditional_default_types import (
    ConditionalStressMarket, ConditionalMarketReceipt, ConditionalPathWeights,
    ConditionalDefaultNettingTerms, NamedDefaultStressRequest,
    ConditionalNettingDefaultLoss, NamedDefaultStressResult, _conditional_mean,
)


def _gap(row, schedule, raw):
    ledger, factors = row.paid_cashflows, row.gap_accumulation
    if ledger is None:
        # The interval (default,closeout] is empty for immediate closeout.
        # Do not infer an empty ledger for any positive gap.
        ledger = PaidCashflowLedger(
            ledger_id=f"immediate-no-gap:{row.netting_set}", netting_set=row.netting_set,
            payment_ids=(), payment_dates=(), amounts=(), currency=raw.currency,
            path_ids=raw.path_ids, identity=raw.identity,
        )
        factors = GapCashflowAccumulationFactors(
            ledger_id=ledger.ledger_id, policy_id="immediate-empty-gap",
            payment_ids=(), default_dates=schedule.default_dates,
            closeout_dates=schedule.closeout_dates, factors=((),),
            currency=raw.currency, path_ids=raw.path_ids, identity=raw.identity,
        )
    return accumulate_gap_cashflows(ledger, schedule, factors)


def run_named_default_stress(request: NamedDefaultStressRequest) -> NamedDefaultStressResult:
    """Apply the existing collateral/closeout kernel to one named default."""
    if type(request) is not NamedDefaultStressRequest:
        raise TypeError("typed NamedDefaultStressRequest required")
    raw = request.market.repriced_marks
    assignments = netting_assignments(request.assignments)
    schedule = CloseoutSchedule((request.default_date,), (request.closeout_date,))
    default_index = raw.dates.index(request.default_date)
    weights = request.path_weights.weights
    by_net = {}
    for row in request.netting_terms:
        active = row.csa_terms is not None
        csa = row.csa_terms if active else CsaTerms(currency=raw.currency)
        margin = row.margin_schedule if active else MarginEventSchedule(raw.dates, ())
        values = _raw_netting_values(raw, assignments, row.netting_set, margin, csa, raw.identity)
        if active and request.market.pre_default_marks is not None and default_index:
            prior = _raw_netting_values(request.market.pre_default_marks, assignments,
                                       row.netting_set, margin, csa, raw.identity)
            values = prior[:default_index] + values[default_index:]
        gap = _gap(row, schedule, raw)
        closeout = collateralized_closeout_paths(
            raw.dates, values, margin, schedule, csa, gap_cashflows=gap,
            identity=raw.identity, netting_set=row.netting_set,
            initial_vm=row.initial_vm, remuneration_fixings=row.remuneration_fixings,
        )
        signed = closeout.raw_exposure[0]
        deflated = deflate_closeout_values(closeout, request.market.numeraires)[0]
        loss = tuple(request.lgd*max(value, 0.) for value in signed)
        discounted_loss = tuple(request.lgd*max(value, 0.) for value in deflated)
        by_net[row.netting_set] = ConditionalNettingDefaultLoss(
            trade_ids=tuple(item.trade_id for item in request.assignments
                            if item.netting_set == row.netting_set),
            collateral_mode="active_cash_vm" if active else "inactive_csa",
            netting_provenance=row.provenance, raw_closeout=closeout,
            deflated_signed_closeout=deflated, loss_at_closeout=loss, deflated_loss=discounted_loss,
            conditional_expected_loss_at_closeout=_conditional_mean(loss, weights),
            conditional_expected_deflated_loss=_conditional_mean(discounted_loss, weights),
        )
    # Do not offset separate legal sets of the same defaulted counterparty.
    loss = tuple(fsum(net.loss_at_closeout[p] for net in by_net.values())
                 for p in range(len(raw.path_ids)))
    discounted_loss = tuple(fsum(net.deflated_loss[p] for net in by_net.values())
                            for p in range(len(raw.path_ids)))
    return NamedDefaultStressResult(
        counterparty=request.counterparty, default_date=request.default_date,
        closeout_date=request.closeout_date, lgd=request.lgd,
        path_weights=request.path_weights, market_receipt=request.market.receipt,
        closeout_numeraires=tuple(request.market.numeraires.values.row(p)[raw.dates.index(request.closeout_date)]
                                  for p in range(len(raw.path_ids))),
        source_digest=stable_digest((
            "named-default-conditional-stress-v1", request.counterparty,
            request.default_date, request.closeout_date, request.market.receipt,
            request.assignments, request.netting_terms, request.lgd, request.path_weights,
        )),
        by_netting_set=by_net, loss_at_closeout=loss, deflated_loss=discounted_loss,
        conditional_expected_loss_at_closeout=_conditional_mean(loss, weights),
        conditional_expected_deflated_loss=_conditional_mean(discounted_loss, weights),
    )


__all__ = [
    "ConditionalStressMarket", "ConditionalMarketReceipt", "ConditionalPathWeights",
    "ConditionalDefaultNettingTerms", "NamedDefaultStressRequest",
    "ConditionalNettingDefaultLoss", "NamedDefaultStressResult", "run_named_default_stress",
]
