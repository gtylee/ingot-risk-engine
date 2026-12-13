"""Transactionally render both native companions from source-authenticated evidence."""
from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.source_calibration_capture import CalibrationCapture, CalibrationFamily
from ingot.adapters.report_inputs.source_calibration_demand import plan_source_calibration
from ingot.reports.market_calibration import MARKET_CALIBRATION_COLUMNS, MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME, render_calibration_cashflows
from ingot.reports.schema import csv_report


@dataclass(frozen=True, slots=True)
class CanonicalCalibration:
    details: str
    cashflows: str
    receipt: tuple[dict[str, object], ...]
    row_count_details: int
    row_count_cashflows: int

    @property
    def files(self) -> dict[str, str]:
        return {
            MARKET_CALIBRATION_FILENAME: self.details,
            MARKET_CALIBRATION_CASHFLOWS_FILENAME: self.cashflows,
        }


def _render(assembly, plan, capture) -> CanonicalCalibration:
    precision = assembly.curves_request.todays_market_calibration_precision
    details, flows, receipt, helper_ids, empty_ids = [], [], [], set(), set()
    flow_keys = set()
    for producer, keys in (("PRICING", plan.pricing), ("XVA", plan.xva)):
        for key in keys:
            value = capture.evidence[key]
            rows = value.wire_rows(precision=precision)
            details.extend(rows)
            if value.helper_bearing is False:
                empty_ids.add(key.wire_key[1])
            elif value.helper_bearing is True:
                helper_ids.add(key.wire_key[1])
            for flow in value.cashflows:
                identity = (flow.market_object_type, flow.market_object_id, flow.pillar_date,
                            flow.rate_helper_type, flow.md_label, flow.cashflow_no, flow.leg_no)
                if identity in flow_keys:
                    raise ValueError(f"duplicate native helper cashflow identity {identity!r}")
                flow_keys.add(identity)
                flows.append(flow)
            receipt.append({
                "producer": producer, "family": key.family.value, "reference": key.reference,
                "wire_type": key.wire_key[0], "wire_id": key.wire_key[1],
                "detail_rows": len(rows), "cashflow_rows": len(value.cashflows),
                "helper_evidence": "computed" if value.helper_bearing else (
                    "source helper-free" if value.helper_bearing is False else "not applicable"),
                **({"native_non_reported_quotes": value.native_non_reported_quotes}
                   if value.native_non_reported_quotes else {}),
            })
    if len({row[:-1] for row in details}) != len(details):
        raise ValueError("duplicate native calibration detail row identity")
    if not flows:
        raise ValueError("canonical calibration for an entirely helper-free market is not represented")
    return CanonicalCalibration(
        csv_report(MARKET_CALIBRATION_COLUMNS, details),
        render_calibration_cashflows(tuple(flows), required_curve_ids=tuple(sorted(helper_ids | empty_ids)),
                                     empty_curve_ids=tuple(sorted(empty_ids))),
        tuple(receipt), len(details), len(flows),
    )


def assemble_canonical_calibration(
    assembly: ExposureMarketAssembly, capture: CalibrationCapture, *, artifacts: tuple,
    source_hashes: tuple[tuple[str, str], ...],
) -> tuple[CanonicalCalibration | None, tuple[str, ...]]:
    """Require every planned source object and applicable native helper ledger.

    The already-built scoped producers supply typed values, not output text.
    No numerical comparisons to a reference file occur in this path.
    """
    try:
        plan = plan_source_calibration(assembly)
        completed = {row["name"] for row in artifacts if row["status"] == "COMPLETE"}
        if not capture.curves_report_completed or not {"npv", "curves", "scenario_cube",
                "aggregation_scenario_data", "static_credit_and_exposure"} <= completed:
            raise ValueError("canonical calibration requires completed PRICING NPV/curves and ordinary static XVA producers")
        if any(row["status"] != "COMPLETE" and row.get("analytic") in {"npv", "cashflow", "simulation", "xva"}
               for row in artifacts if row.get("requested", True)):
            raise ValueError("an incomplete PRICING or XVA producer cannot attest calibration demand")
        keys = ("oreXml", "marketConfigFile", "curveConfigFile", "conventionsFile",
                "marketDataFile", "fixingDataFile")
        if dict(source_hashes) != {name: assembly.source_sha256[name] for name in keys}:
            raise ValueError("scoped rate calibration does not share the completed source market")
        if capture.blockers:
            return None, tuple(capture.blockers)
        expected = {*plan.pricing, *plan.xva}
        missing, unexpected = expected - capture.evidence.keys(), capture.evidence.keys() - expected
        if missing or unexpected:
            keys = lambda items: tuple(sorted(f"{key.family.value}: {key.reference}" for key in items))
            return None, (
                *(f"missing measured detail or helper coverage: {ref}" for ref in keys(missing)),
                *(f"unplanned measured source object: {ref}" for ref in keys(unexpected)),
            )
        for key in plan.pricing:
            evidence = capture.evidence[key]
            if key.family is CalibrationFamily.NOMINAL:
                helpers = {(helper.label, pillar) for helper in evidence.detail.helpers
                           for pillar in helper.pillar_dates}
                flows = {(row.md_label, row.pillar_date) for row in evidence.cashflows}
                if helpers != flows or bool(helpers) != evidence.helper_bearing:
                    raise ValueError(f"nominal quote pillars and helper ledgers disagree for {key.reference}")
        result = _render(assembly, plan, capture)
        assembly.assert_sources_unchanged()
        return result, ()
    except (ValueError, RuntimeError, ArithmeticError, TypeError, OSError, KeyError, ET.ParseError) as exc:
        return None, (str(exc),)
