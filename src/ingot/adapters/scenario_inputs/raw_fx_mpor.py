"""Sourced USD SpreadCDS and settlement-aware MPOR for one GBP/USD forward."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import exp

import QuantLib as ql

from ingot.adapters.ore_credit_input import RawCreditInputs
from ingot.collateral import (CloseoutSchedule, CsaTerms, GapCashflowAccumulationFactors,
                              MarginEventSchedule, PaidCashflowLedger,
                              accumulate_gap_cashflows, collateralized_closeout_paths)
from ingot.collateral.types import CollateralizedCloseoutPaths, GapCashflowPaths
from ingot.credit.bootstrap import (BootstrappedCreditCurve, bootstrap_spread_cds,
                                    credit_inputs_on_dates)
from ingot.curve_views import curve_fingerprint
from ingot.exposure.closeout import (CloseoutCreditAdjustment, DefaultProbabilityIncrements,
                                     DeflatedCloseoutPaths, deflate_closeout_paths,
                                     integrate_closeout_credit)
from ingot.exposure.lifecycle_credit import BoundNettingCredit
from ingot.adapters.scenario_inputs.raw_fx_credit import (RawStochasticFxCreditRun,
                                                   bind_stochastic_fx_exposure_credit)
from ingot.adapters.scenario_inputs.raw_stochastic_fx import RawStochasticGbpUsdForwardRun


@dataclass(frozen=True, slots=True)
class RawFxUsdCreditCurves:
    counterparty: BootstrappedCreditCurve
    own: BootstrappedCreditCurve
    discount_source_digest: str


def bootstrap_raw_fx_usd_credit(
    scenario: RawStochasticGbpUsdForwardRun,
    counterparty_input: RawCreditInputs,
    own_input: RawCreditInputs,
) -> RawFxUsdCreditCurves:
    """Bootstrap two named SpreadCDS curves against the selected raw USD OIS."""
    if not isinstance(scenario, RawStochasticGbpUsdForwardRun):
        raise TypeError("typed raw stochastic FX scenario is required")
    if not isinstance(counterparty_input, RawCreditInputs) or not isinstance(own_input, RawCreditInputs):
        raise TypeError("two parsed raw SpreadCDS inputs are required")
    asof = scenario.paths.identity.clock_reference_date
    discount_id = scenario.market.provenance["discount:USD"]["curve_id"]
    accepted_discount_ids = {discount_id, f"Yield/USD/{discount_id}"}
    if (counterparty_input.obligor != scenario.trade.counterparty
            or own_input.obligor == counterparty_input.obligor
            or any(raw.currency != "USD" or raw.asof != asof
                   or raw.discount_curve_id not in accepted_discount_ids
                   for raw in (counterparty_input, own_input))):
        raise ValueError("raw credit obligor, currency, asof and USD discount source must match FX")
    digest = curve_fingerprint(scenario.curves["USD"], (asof,), (0.,))
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    settings.evaluationDate = ql.Date(asof.day, asof.month, asof.year)
    try:
        handle = ql.YieldTermStructureHandle(scenario.market.discount_curves["USD"])
        args = dict(discount_curves={key: handle for key in accepted_discount_ids},
                    discount_source_digests={key: digest for key in accepted_discount_ids})
        cp = bootstrap_spread_cds(counterparty_input, **args)
        own = bootstrap_spread_cds(own_input, **args)
    finally:
        settings.evaluationDate = previous
    return RawFxUsdCreditCurves(cp, own, digest)


def bound_raw_fx_credit(scenario: RawStochasticGbpUsdForwardRun,
                        curves: RawFxUsdCreditCurves,
                        dates: tuple[date, ...]) -> BoundNettingCredit:
    """Sample raw named obligor survival on an exact endpoint/default grid."""
    if not isinstance(curves, RawFxUsdCreditCurves):
        raise TypeError("typed raw USD credit curves are required")
    identity = scenario.paths.identity
    discount_id = scenario.market.provenance["discount:USD"]["curve_id"]
    accepted_discount_ids = {discount_id, f"Yield/USD/{discount_id}"}
    if (curves.counterparty.obligor != scenario.trade.counterparty
            or curves.counterparty.currency != "USD" or curves.own.currency != "USD"
            or curves.counterparty.discount_curve_id not in accepted_discount_ids
            or curves.own.discount_curve_id not in accepted_discount_ids
            or curves.counterparty.discount_source_digest != curves.discount_source_digest
            or curves.own.discount_source_digest != curves.discount_source_digest
            or curves.discount_source_digest != curve_fingerprint(scenario.curves["USD"],
                                                                   (identity.clock_reference_date,), (0.,))):
        raise ValueError("credit obligors and USD discount source must match scenario")
    credit = credit_inputs_on_dates(
        curves.counterparty, curves.own, dates,
        counterparty_obligor=curves.counterparty.obligor,
        own_obligor=curves.own.obligor, clock_id=identity.day_counter,
    )
    return BoundNettingCredit(scenario.trade.netting_set, "USD", identity,
                              curves.counterparty.obligor, curves.own.obligor, credit)


@dataclass(frozen=True, slots=True)
class FxMporCreditRun:
    endpoint: RawStochasticFxCreditRun
    paid_ledger: PaidCashflowLedger
    accumulation: GapCashflowAccumulationFactors
    gap_cashflows: GapCashflowPaths
    raw_closeout: CollateralizedCloseoutPaths
    deflated_closeout: DeflatedCloseoutPaths
    closeout_adjustment: CloseoutCreditAdjustment


def value_fx_mpor_credit(
    scenario: RawStochasticGbpUsdForwardRun,
    schedule: CloseoutSchedule,
    endpoint_credit: BoundNettingCredit,
    closeout_credit: BoundNettingCredit,
    *, credit_source_kind: str, terms: CsaTerms,
    margin_call_dates: tuple[date, ...] = (), initial_vm: float = 0.0,
) -> FxMporCreditRun:
    """Keep endpoint CVA/DVA separate from exact-date MPOR closeout CVA/DVA."""
    if not isinstance(schedule, CloseoutSchedule) or not isinstance(terms, CsaTerms):
        raise TypeError("typed closeout schedule and CSA terms are required")
    endpoint = bind_stochastic_fx_exposure_credit(scenario, endpoint_credit,
                                                   credit_source_kind=credit_source_kind)
    identity = scenario.paths.identity
    dates = scenario.values.dates
    if (closeout_credit.identity != identity
            or closeout_credit.netting_set != scenario.trade.netting_set
            or closeout_credit.currency != "USD"
            or closeout_credit.counterparty_obligor != endpoint_credit.counterparty_obligor
            or closeout_credit.own_obligor != endpoint_credit.own_obligor
            or closeout_credit.credit.dates != (identity.clock_reference_date,) + schedule.default_dates
            or closeout_credit.credit.provenance != endpoint_credit.credit.provenance):
        raise ValueError("MPOR credit obligors, source and default dates must match endpoint binding")
    endpoint_inputs, closeout_inputs = endpoint_credit.credit, closeout_credit.credit
    endpoint_index = {day: i for i, day in enumerate(endpoint_inputs.dates)}
    if (closeout_inputs.clock_id != identity.day_counter
            or endpoint_inputs.counterparty_recovery != closeout_inputs.counterparty_recovery
            or endpoint_inputs.own_recovery != closeout_inputs.own_recovery
            or any(day not in endpoint_index for day in closeout_inputs.dates)
            or any(endpoint_inputs.counterparty_survival[endpoint_index[day]] != cp
                   or endpoint_inputs.own_survival[endpoint_index[day]] != own
                   for day, cp, own in zip(closeout_inputs.dates,
                                           closeout_inputs.counterparty_survival,
                                           closeout_inputs.own_survival))):
        raise ValueError("MPOR and endpoint credit clock, recovery and overlapping survival must match")
    if terms.currency != "USD":
        raise ValueError("USD CSA terms are required")
    margin = MarginEventSchedule(dates, margin_call_dates)
    if any(day not in dates for day in schedule.default_dates + schedule.closeout_dates):
        raise ValueError("default and closeout dates must be exact scenario dates")
    settlement = scenario.values.settlement_date
    payment_index = dates.index(settlement)
    payment_id = f"{scenario.trade.trade_id}:signed-settlement:{settlement.isoformat()}"
    ledger = PaidCashflowLedger(
        f"{scenario.trade.trade_id}:paid-fx", scenario.trade.netting_set,
        (payment_id,), (settlement,),
        (tuple(float(x) for x in scenario.values.paid_cashflows[payment_index]),),
        "USD", identity.path_ids, identity,
    )
    log_account = scenario.paths.log_domestic_account
    factors = tuple(
        (tuple(exp(float(log_account[dates.index(closeout), p]
                         - log_account[payment_index, p]))
               for p in range(len(identity.path_ids))),)
        for closeout in schedule.closeout_dates
    )
    accumulation = GapCashflowAccumulationFactors(
        ledger.ledger_id, f"USD-bank-account-ratio:{identity.run_id}",
        ledger.payment_ids, schedule.default_dates, schedule.closeout_dates,
        factors, "USD", identity.path_ids, identity,
    )
    gap = accumulate_gap_cashflows(ledger, schedule, accumulation)
    raw = collateralized_closeout_paths(
        dates, scenario.values.marks, margin, schedule, terms,
        gap_cashflows=gap, identity=identity,
        netting_set=scenario.trade.netting_set, initial_vm=initial_vm,
    )
    cp = DefaultProbabilityIncrements(
        schedule.default_dates,
        tuple(a - b for a, b in zip(closeout_credit.credit.counterparty_survival,
                                    closeout_credit.credit.counterparty_survival[1:])),
        closeout_credit.counterparty_obligor, "counterparty", identity,
    )
    own = DefaultProbabilityIncrements(
        schedule.default_dates,
        tuple(a - b for a, b in zip(closeout_credit.credit.own_survival,
                                    closeout_credit.credit.own_survival[1:])),
        closeout_credit.own_obligor, "own", identity,
    )
    deflated = deflate_closeout_paths(raw, endpoint.numeraires, cp, own)
    adjustment = integrate_closeout_credit(
        deflated, counterparty_recovery=closeout_credit.credit.counterparty_recovery,
        own_recovery=closeout_credit.credit.own_recovery,
    )
    return FxMporCreditRun(endpoint, ledger, accumulation, gap, raw, deflated,
                           replace(adjustment, credit_provenance=closeout_credit.credit.provenance))
