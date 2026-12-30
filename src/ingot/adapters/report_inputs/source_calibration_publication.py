"""Attach source-built calibration diagnostics without changing original analytics."""
from __future__ import annotations

from dataclasses import replace
from xml.etree import ElementTree as ET

from ingot.adapters.ore_equity_source_xml import source_boolean, unique_node

from ingot.adapters.report_inputs.source_calibration_reports import (
    CALIBRATION_COVERAGE_FILENAME, build_requested_source_calibration_reports,
    requested_source_calibration_spec,
)
from ingot.adapters.report_inputs.source_calibration_canonical import assemble_canonical_calibration
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME


def _deferred_lazy_market_blocker(source: ET.Element) -> str | None:
    """Do not measure a demand-only subset as though eager inventory were known."""
    try:
        for flag, required in (("lazyMarketBuilding", True), ("entireMarket", False)):
            node = unique_node(source, f"./Setup/Parameter[@name='{flag}']")
            if node is not None and (set(node.attrib) != {"name"} or len(node)
                                     or source_boolean((node.text or "").strip(), flag) != required):
                raise ValueError(f"deferred calibration evidence does not cover Setup {flag}={node.text!r}")
    except ValueError as exc:
        return str(exc)
    return None


def _defer_explicit_calibration_without_curves(bundle, *, pricing_assembly=None, generated_paths=None):
    """The native calibration switch is independent of the curves grid."""
    if bundle.capability != "exposure_linear_lgm_original":
        return bundle
    root = ET.parse(bundle.entrypoint).getroot()
    controls = root.findall(
        "./Analytics/Analytic[@type='curves']/Parameter[@name='outputTodaysMarketCalibration']")
    if not controls:
        # This gate covers explicit demand only; it does not change default
        # request handling on other supported original CLI paths.
        return bundle
    status = "DEFERRED"
    reason = "native calibration inventory is not verified without the active curves grid"
    try:
        if len(controls) != 1 or len(controls[0]):
            raise ValueError("ambiguous outputTodaysMarketCalibration")
        if not source_boolean((controls[0].text or "").strip(), "outputTodaysMarketCalibration"):
            return bundle
    except ValueError as exc:
        status, reason = "UNSUPPORTED", str(exc)
    artifact = dict(name="market_calibration", analytic="curves", requested=True,
                    status=status, output_files=(), row_count=None, blockers=(reason,),
                    unavailable_native_outputs=(MARKET_CALIBRATION_FILENAME,
                                                MARKET_CALIBRATION_CASHFLOWS_FILENAME))
    market_blocker = _deferred_lazy_market_blocker(root) if status == "DEFERRED" else None
    if market_blocker is not None:
        artifact["blockers"] = (*artifact["blockers"], market_blocker)
    if status == "DEFERRED" and market_blocker is None and pricing_assembly is not None:
        from ingot.adapters.report_inputs.pricing_calibration_inventory import completed_pricing_curve_roots

        if pricing_assembly.source_sha256["oreXml"] == bundle.source_sha256:
            inventory = completed_pricing_curve_roots(pricing_assembly, artifacts=bundle.artifacts)
            if inventory is not None:
                artifact["pricing_nominal_root_evidence"] = inventory.metadata()
            if generated_paths is not None:
                from ingot.adapters.report_inputs.xva_calibration_inventory import completed_scenario_curve_roots

                xva_roots = completed_scenario_curve_roots(pricing_assembly, generated_paths, artifacts=bundle.artifacts)
                if xva_roots is not None:
                    artifact["xva_scenario_nominal_root_evidence"] = xva_roots.metadata()
                    from ingot.adapters.report_inputs.deferred_commodity_price import deferred_commodity_price_evidence

                    commodity_price = deferred_commodity_price_evidence(pricing_assembly, root)
                    if commodity_price is not None:
                        artifact["commodity_price_evidence"] = commodity_price
                    from ingot.adapters.report_inputs.deferred_equity import deferred_equity_evidence

                    equity = deferred_equity_evidence(pricing_assembly, root)
                    if equity is not None:
                        artifact["equity_evidence"] = equity
                    if inventory is not None:
                        from ingot.adapters.report_inputs.nominal_calibration_replay import nominal_report_lookup_evidence

                        replay = nominal_report_lookup_evidence(pricing_assembly, inventory, xva_roots)
                        if replay is not None:
                            artifact["nominal_report_lookup_evidence"] = replay
    return replace(bundle, artifacts=(*bundle.artifacts, artifact), complete=False)


def attach_source_calibration_reports(bundle, *, volatility_assembly=None, calibration_capture=None,
                                      generated_paths=None, paths=None):
    """Keep publication transactional and explicitly distinguish scoped results."""
    if bundle.error or not bundle.reports:
        return bundle
    if "curves" not in bundle.requested_analytics:
        return _defer_explicit_calibration_without_curves(bundle, pricing_assembly=volatility_assembly,
                                                        generated_paths=generated_paths)
    expected_names = {MARKET_CALIBRATION_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME}
    try:
        requested = requested_source_calibration_spec(bundle.entrypoint.read_bytes())
        if requested is None:
            return bundle
        options = {**({"capture": calibration_capture} if calibration_capture is not None else {}),
                   **({"paths": paths} if paths is not None else {})}
        result = build_requested_source_calibration_reports(bundle.entrypoint, **options)
        if result is None:
            raise ValueError("requested today's-market calibration reports were not produced")
    except (ValueError, RuntimeError, ArithmeticError, OSError, KeyError) as exc:
        # Keep all successfully computed files, but never promote a source
        # request with a missing required companion to complete. Malformed
        # active curves parameters are also a requested/reportability failure.
        artifact = dict(name="market_calibration", analytic="curves",
                        requested=True, status="UNSUPPORTED",
                        output_files=(), row_count=None, blockers=(str(exc),),
                        unavailable_native_outputs=tuple(sorted(expected_names)))
        return replace(bundle, artifacts=(*bundle.artifacts, artifact), complete=False)
    if set(bundle.reports) & set(result.files):
        raise ValueError("raw calibration report collides with a source output")
    reports = {**bundle.reports, **result.files}
    artifacts = []
    # Replace a stale unsupported companion artifact when it exists. The
    # broader curves gate (inflation/credit/other outputs) stays unchanged.
    for row in bundle.artifacts:
        if set(row.get("output_files", ())) == expected_names:
            continue
        artifacts.append(dict(row))
    blockers = (() if result.complete else (
        "scoped rates calibration companions are published; missing source "
        "objects or helper ledgers are identified in calibration coverage",
    ))
    artifact = dict(name="market_calibration", analytic="curves", requested=True,
                    status="COMPLETE" if result.complete else "PARTIAL",
                    output_files=tuple(result.files), row_count=None, blockers=blockers,
                    coverage_file=CALIBRATION_COVERAGE_FILENAME,
                    unavailable_native_outputs=tuple(sorted(expected_names - set(result.files))))
    artifacts.append(artifact)
    if bundle.capability == "exposure_linear_lgm_original" and (not result.complete or calibration_capture is not None):
        from ingot.adapters.report_inputs.source_volatility_reports import (
            VOL_CALIBRATION_COVERAGE_FILENAME, build_source_volatility_reports,
        )

        vol = build_source_volatility_reports(
            bundle.entrypoint, expected_source=dict(result.source_hashes), assembly=volatility_assembly,
            capture=calibration_capture)
        if vol is not None:
            if set(reports) & set(vol.files):
                raise ValueError("scoped volatility report collides with a source output")
            reports.update(vol.files)
            artifacts.append(dict(
                name="market_calibration_volatility_scoped", analytic="curves", requested=True,
                status="PARTIAL", output_files=tuple(vol.files), row_count=vol.row_count,
                blockers=vol.blockers or ("scoped volatility metadata only; not full market calibration",),
                coverage_file=VOL_CALIBRATION_COVERAGE_FILENAME,
            ))
    if calibration_capture is not None:
        canonical, errors = assemble_canonical_calibration(
            volatility_assembly, calibration_capture, artifacts=bundle.artifacts,
            source_hashes=result.source_hashes)
        if canonical is None:
            artifact.update(status="PARTIAL", blockers=errors)
        elif expected_names & {name.casefold() for name in reports}:
            # Preserve already priced files; conflicting configured names
            # must not be overwritten with calibration contents.
            artifact.update(status="PARTIAL", blockers=("configured report collides with native calibration filenames",))
        else:
            reports.update(canonical.files)
            artifact.update(
                status="COMPLETE", output_files=tuple(canonical.files), unavailable_native_outputs=(),
                blockers=(), row_count=canonical.row_count_details,
                helper_cashflow_row_count=canonical.row_count_cashflows,
                scope="ordinary PRICING and XVA native Today's Market calibration",
                source_objects=canonical.receipt,
                source_sha256={**volatility_assembly.source_sha256,
                               "simulationFile": volatility_assembly.simulation_source.source_sha256},
            )
        # Scope-level views are diagnostics of the completed companion,
        # rather than a second request for the same underlying calibration.
        complete = (artifact["status"] == "COMPLETE"
                    and all(row["status"] == "COMPLETE" for row in bundle.artifacts if row["requested"]))
    else:
        # Preserve existing routes and never promote a bundle that was
        # incomplete for some other reason.
        complete = bundle.complete and result.complete
    return replace(bundle, reports=reports, artifacts=tuple(artifacts), complete=complete)
