"""Bind captured CPI values to configured cashflow discounting and reports."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping

import QuantLib as ql

from ingot.adapters.report_inputs.source_calibration_capture import (
    CalibrationCapture, CalibrationEvidence, CalibrationFamily, CalibrationObject,
)

from ingot.market_builders.inflation_curve import InflationCurveCalibration
from ingot.reports.inflation_calibration import CpiCalibrationDetails, render_cpi_calibration_details
from ingot.reports.market_calibration_full import CalibrationCashflow, render_calibration_cashflows

CPI_CALIBRATION_DETAILS_FILENAME = "todaysmarketcalibration_cpi_scoped.csv"
CPI_CALIBRATION_CASHFLOWS_FILENAME = "todaysmarketcalibration_cashflows_cpi_scoped.csv"
# Pinned ORE inflationcurve.cpp supplies its ZC helper's report nominal.
_ZC_HELPER_NOTIONAL = 1_000_000.0


@dataclass(frozen=True, slots=True)
class SourceCpiCalibration:
    reference: str
    nominal_reference: str
    nominal_identity: str
    details: CpiCalibrationDetails | None
    cashflows: tuple[CalibrationCashflow, ...]
    detail_blocker: str = ""
    cashflow_blocker: str = ""

    def __post_init__(self):
        rows = tuple(self.cashflows)
        if (not self.reference or not self.nominal_reference or not self.nominal_identity
                or (self.details is None) != bool(self.detail_blocker)
                or (not rows) != bool(self.cashflow_blocker)):
            raise ValueError("CPI report coverage needs measured data or an explicit blocker")
        if rows:
            if self.details is None:
                raise ValueError("CPI ledgers require measured pillar identities")
            expected = tuple((p.pillar_date, p.quote_id, leg)
                             for p in self.details.evidence.pillars for leg in (0, 1))
            if (any(row.market_object_id != self.details.market_object_id
                    or row.market_object_type != "inflationCurve" for row in rows)
                    or tuple((row.pillar_date, row.md_label, row.leg_no)
                             for row in rows) != expected):
                raise ValueError("CPI helper rows do not cover all measured pillars")
        object.__setattr__(self, "cashflows", rows)


def bind_source_cpi_calibration(
    calibration: InflationCurveCalibration, *, reference: str, nominal_reference: str,
    nominal: ql.YieldTermStructure, calendar: str, asof: date,
) -> SourceCpiCalibration:
    """Use the same selected, dated nominal handle, not a substitute discount curve."""
    if calibration.curve.curve_id != reference or calibration.curve.asof != asof:
        raise ValueError("CPI report calibration does not identify the selected curve/asof")
    curve_id = reference.rsplit("/", 1)[-1]
    evidence = calibration.zero_evidence
    if evidence is None:
        reason = calibration.evidence_blocker or "live CPI calibration evidence unavailable"
        return SourceCpiCalibration(
            reference, nominal_reference, calibration.nominal_curve_identity, None, (),
            detail_blocker=reason, cashflow_blocker=reason,
        )
    details = CpiCalibrationDetails(curve_id, calendar, evidence)
    rows = []
    blocker = evidence.cashflow_blocker
    if not blocker:
        try:
            if nominal.referenceDate() != ql.Date.from_date(asof):
                raise ValueError("CPI helper discount reference date differs from source as-of")
            currency = calibration.curve.currency
            for exchange in evidence.exchanges:
                if exchange.pay_date <= asof:
                    raise ValueError("CPI helper requires a live maturity payment")
                discount = float(nominal.discount(ql.Date.from_date(exchange.pay_date)))
                for leg, growth in enumerate((exchange.fixed_growth, exchange.indexed_growth)):
                    amount = growth * _ZC_HELPER_NOTIONAL
                    value = amount * discount
                    rows.append(CalibrationCashflow(
                        market_object_id=curve_id, pillar_date=exchange.pillar_date,
                        rate_helper_type="ZeroCouponInflation", md_label=exchange.quote_id,
                        cashflow_no=1, leg_no=leg, pay_date=exchange.pay_date,
                        flow_type=("Interest", "Index")[leg], amount=amount,
                        currency_code=currency, coupon=None, accrual=None,
                        accrual_start_date=None, accrual_end_date=None, accrued_amount=None,
                        fixing_date=exchange.fixing_date if leg else None,
                        fixing_value=exchange.fixing_value if leg else None,
                        notional=_ZC_HELPER_NOTIONAL, discount_factor=discount,
                        present_value=value, fx_rate_local_base=1.0,
                        present_value_base=value, base_currency=currency,
                        market_object_type="inflationCurve",
                    ))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            rows, blocker = [], str(exc)
    return SourceCpiCalibration(
        reference, nominal_reference, calibration.nominal_curve_identity,
        details, tuple(rows), cashflow_blocker=blocker,
    )


def publish_cpi_calibration(
    *, requested_references: tuple[str, ...], objects: tuple[SourceCpiCalibration, ...],
    source_blockers: Mapping[str, str], source_hashes: tuple[tuple[str, str], ...],
    precision: int, capture: CalibrationCapture | None = None,
) -> tuple[dict[str, str], tuple[dict, ...]]:
    """Scoped artifacts never attest completeness of the full native companions."""
    if not requested_references:
        return {}, ()
    by_ref = {item.reference: item for item in objects}
    if (len(by_ref) != len(objects) or not set(by_ref) <= set(requested_references)
            or len(set(requested_references)) != len(requested_references)):
        raise ValueError("CPI calibration objects differ from the requested physical references")
    ordered = tuple(by_ref[r] for r in sorted(by_ref))
    if capture is not None:
        for item in ordered:
            if item.details is not None and item.cashflows:
                capture.add(CalibrationEvidence(
                    CalibrationObject(CalibrationFamily.CPI, item.reference),
                    item.details, item.cashflows, helper_bearing=True))
    details = tuple(item.details for item in ordered if item.details is not None)
    exchanges = tuple(row for item in ordered for row in item.cashflows)
    reports = {}
    if details:
        reports[CPI_CALIBRATION_DETAILS_FILENAME] = render_cpi_calibration_details(details, precision=precision)
    if exchanges:
        reports[CPI_CALIBRATION_CASHFLOWS_FILENAME] = render_calibration_cashflows(
            exchanges, required_curve_ids=tuple(item.details.market_object_id
                                                for item in ordered if item.cashflows),
        )
    artifacts = []
    for label, filename, complete, blocker_name in (
        ("details", CPI_CALIBRATION_DETAILS_FILENAME, lambda v: v.details is not None, "detail_blocker"),
        ("cashflows", CPI_CALIBRATION_CASHFLOWS_FILENAME, lambda v: bool(v.cashflows), "cashflow_blocker"),
    ):
        rows, blockers = [], []
        for reference in sorted(requested_references):
            item = by_ref.get(reference)
            if item is not None and complete(item):
                rows.append({
                    "reference": reference, "nominal_reference": item.nominal_reference,
                    "nominal_identity": item.nominal_identity,
                    "helper_count": len(item.details.evidence.pillars),
                })
            else:
                reason = (getattr(item, blocker_name) if item is not None else
                          source_blockers.get(reference, "selected CPI source object was not built"))
                blockers.append(f"{reference}: {reason}")
        has_file = filename in reports
        artifacts.append({
            "name": f"market_calibration_cpi_{label}", "analytic": "curves", "requested": True,
            "status": "PARTIAL" if has_file and blockers else "COMPLETE" if has_file else "UNSUPPORTED",
            "output_files": (filename,) if has_file else (),
            "row_count": reports[filename].count("\n") - 1 if has_file else None,
            "scope": "selected zero-inflation objects only; not the full native calibration report",
            "blockers": tuple(blockers), "curves": tuple(rows), "source_sha256": dict(source_hashes),
        })
    return reports, tuple(artifacts)
