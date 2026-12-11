"""Exposure and payment-ledger operations for staged API valuations."""
from __future__ import annotations

import numpy as np

from ingot.domain.exposure_request import EPE, ENE, PFE, DigitalCV
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.weighted_estimation import estimate_pfe
from ingot.staged_api_types import (
    EquityOptionValuations, PairedCollateralRequest, StagedExposureResult,
    SwapValuations,
)


def paid_cashflow_ledger(*, valuations: SwapValuations, netting_set: str):
    """Create a same-identity signed payment ledger from the valued coupons."""
    from ingot.collateral.types import PaidCashflowLedger
    if not isinstance(valuations, SwapValuations):
        raise TypeError("paid_cashflow_ledger requires valuations=SwapValuations")
    if (not isinstance(netting_set, str) or not netting_set.strip()
            or netting_set not in valuations.assignments.netting_sets):
        raise ValueError("paid cashflow ledger requires an assigned netting set")
    rows = []
    for trade_id, assigned in zip(valuations.trade_ids, valuations.assignments.netting_sets):
        if assigned != netting_set:
            continue
        for index, day in enumerate(valuations.dates):
            amount = valuations.paid_flows[trade_id][index]
            if np.any(amount):
                rows.append((day, f"{trade_id}:{day.isoformat()}", amount))
    rows.sort(key=lambda row: (row[0], row[1]))
    return PaidCashflowLedger(
        ledger_id=f"staged-paid:{valuations.identity.run_id}:{netting_set}",
        netting_set=netting_set, payment_ids=tuple(row[1] for row in rows),
        payment_dates=tuple(row[0] for row in rows),
        amounts=tuple(tuple(float(x) for x in row[2]) for row in rows),
        currency=valuations.identity.measure_currency, path_ids=valuations.identity.path_ids,
        identity=valuations.identity)


def _equity_option_exposure(valuations: EquityOptionValuations, measures):
    selected = tuple(measures) or (EPE(), ENE(), PFE())
    if any(not isinstance(item, (EPE, ENE, PFE)) for item in selected):
        raise UnsupportedAnalyticsError("equity staged exposure supports EPE, ENE and empirical PFE")
    if any(isinstance(item, PFE) and isinstance(item.method, DigitalCV) for item in selected):
        raise UnsupportedAnalyticsError("DigitalCV requires retained Gaussian innovations")
    marks = valuations.marks
    weights = np.ones(len(marks))
    epe = (float(np.maximum(marks, 0.).mean())
           if any(isinstance(item, EPE) for item in selected) else None)
    ene = (float(np.maximum(-marks, 0.).mean())
           if any(isinstance(item, ENE) for item in selected) else None)
    pfe = []
    for measure in (item for item in selected if isinstance(item, PFE)):
        estimate = estimate_pfe(marks, np.zeros((len(marks), 0)), weights,
                                 measure.quantile, measure.method)
        from ingot.native_exposure_sampling import PFEResult
        pfe.append(PFEResult(measure, (estimate[0],), (estimate[1],)))
    from ingot.native_exposure_sampling import ExposureMeasureResult
    result = ExposureMeasureResult(
        (epe,) if epe is not None else None,
        (ene,) if ene is not None else None, tuple(pfe), None, None)
    return StagedExposureResult({valuations.netting_set: result})


def exposure(*, valuations: SwapValuations | EquityOptionValuations,
             collateral=None, measures=()) -> StagedExposureResult:
    """Aggregate exact signed swap marks for typed exposure measures."""
    if isinstance(valuations, EquityOptionValuations):
        if collateral is not None:
            raise UnsupportedAnalyticsError("equity option states do not supply a swap collateral ledger")
        return _equity_option_exposure(valuations, measures)
    if not isinstance(valuations, SwapValuations):
        raise TypeError("exposure requires staged swap or equity option valuations")
    if collateral is not None and not isinstance(collateral, PairedCollateralRequest):
        raise TypeError("collateral must be PairedCollateralRequest")
    selected = tuple(measures) or (EPE(), ENE(), PFE())
    if any(not isinstance(item, (EPE, ENE, PFE)) for item in selected):
        raise UnsupportedAnalyticsError("staged exposure currently supports EPE, ENE and PFE")
    from ingot.native_exposure_sampling import ExposureMeasureResult, PFEResult
    output = {}
    npath = len(valuations.identity.path_ids)
    weights = np.ones(npath)
    for netting_set in dict.fromkeys(valuations.assignments.netting_sets):
        trade_keys = tuple(key for key, net in zip(valuations.trade_ids,
                                                   valuations.assignments.netting_sets)
                           if net == netting_set)
        netted = np.add.reduce([valuations.marks[key] for key in trade_keys])
        epe = (tuple(float(np.maximum(netted[i], 0.).mean()) for i in range(len(valuations.dates)))
               if any(isinstance(item, EPE) for item in selected) else None)
        ene = (tuple(float(np.maximum(-netted[i], 0.).mean()) for i in range(len(valuations.dates)))
               if any(isinstance(item, ENE) for item in selected) else None)
        pfes = []
        for item in (measure for measure in selected if isinstance(measure, PFE)):
            if isinstance(item.method, DigitalCV):
                raise UnsupportedAnalyticsError(
                    "DigitalCV requires retained Gaussian innovations; use empirical PFE in this staged slice")
            estimates = tuple(estimate_pfe(netted[i], np.zeros((npath, i)), weights,
                                           item.quantile, item.method)
                              for i in range(len(valuations.dates)))
            pfes.append(PFEResult(item, tuple(row[0] for row in estimates),
                                  tuple(row[1] for row in estimates)))
        output[netting_set] = ExposureMeasureResult(epe, ene, tuple(pfes), None, None)
    if collateral is None:
        return StagedExposureResult(output)
    if collateral.netting_set not in output:
        raise ValueError("paired collateral netting set is absent from valuation assignments")
    if (collateral.gap_cashflows.identity != valuations.identity
            or collateral.gap_cashflows.path_ids != valuations.identity.path_ids
            or collateral.gap_cashflows.netting_set != collateral.netting_set):
        raise ValueError("gap cashflows must use the exact valuation scenario and netting set")
    if (collateral.margin_schedule.dates != valuations.dates
            or not set(collateral.closeout_schedule.default_dates) <= set(valuations.dates)
            or not set(collateral.closeout_schedule.closeout_dates) <= set(valuations.dates)):
        raise ValueError("collateral and closeout events must lie on the exact valued date grid")
    from ingot.collateral.gap import paid_cashflow_ledger_fingerprint
    source_ledger = paid_cashflow_ledger(
        valuations=valuations, netting_set=collateral.netting_set)
    if (collateral.gap_cashflows.source_ledger_id != source_ledger.ledger_id
            or collateral.gap_cashflows.source_payment_ids != source_ledger.payment_ids
            or collateral.gap_cashflows.source_ledger_fingerprint
            != paid_cashflow_ledger_fingerprint(source_ledger)):
        raise ValueError("gap cashflows must derive from the exact valuation paid-flow ledger")
    from ingot.collateral.adapter import collateral_history_and_closeout_from_raw_marks
    vm, closeout = collateral_history_and_closeout_from_raw_marks(
        valuations.raw_cube, valuations.assignments, collateral.netting_set,
        collateral.margin_schedule, collateral.closeout_schedule,
        collateral.gap_cashflows, collateral.terms,
        expected_identity=valuations.identity, initial_vm=collateral.initial_vm)
    closeout_values = np.asarray(closeout.raw_exposure, dtype=float)
    collateralized_epe = (tuple(float(np.maximum(row, 0.0).mean())
                                for row in closeout_values)
                          if any(isinstance(item, EPE) for item in selected) else None)
    collateralized_ene = (tuple(float(np.maximum(-row, 0.0).mean())
                                for row in closeout_values)
                          if any(isinstance(item, ENE) for item in selected) else None)
    collateralized_pfe = []
    for item in (measure for measure in selected if isinstance(measure, PFE)):
        if isinstance(item.method, DigitalCV):
            raise UnsupportedAnalyticsError(
                "DigitalCV requires retained Gaussian innovations; use empirical PFE in this staged slice")
        estimates = tuple(estimate_pfe(row, np.zeros((npath, i)), weights,
                                       item.quantile, item.method)
                          for i, row in enumerate(closeout_values))
        collateralized_pfe.append(PFEResult(item, tuple(row[0] for row in estimates),
                                            tuple(row[1] for row in estimates)))
    collateralized = ExposureMeasureResult(
        collateralized_epe, collateralized_ene, tuple(collateralized_pfe), None, None)
    return StagedExposureResult(
        output, vm, closeout, {collateral.netting_set: collateralized})
