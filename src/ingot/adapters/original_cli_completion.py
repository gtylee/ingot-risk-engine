"""Artifact shape and completion predicates for original report publication."""

from collections.abc import Mapping, Sequence


def artifacts_complete(artifacts: Sequence[Mapping[str, object]]) -> bool:
    """Check the status of every requested artifact, including supplemental outputs."""
    return all(row["status"] == "COMPLETE" for row in artifacts if row["requested"])


def core_analytics_complete(
    requested_analytics: Sequence[str], artifacts: Sequence[Mapping[str, object]],
) -> bool:
    # Every requested analytic is economically required unless it is one of
    # the explicitly supplemental report families. Unknown requested types
    # remain required, so a newly supported analytic cannot silently make an
    # incomplete request look complete.
    supplemental = {"additional_results", "market_calibration", "curves"}
    # Standalone xvaSensitivity is its own requested analytic. Nested CVA
    # sensitivity outputs remain artifacts of the xva analytic and are
    # checked with the rest of that request.
    required = set(requested_analytics) - supplemental
    if not required:
        return False
    for analytic in required:
        rows = tuple(row for row in artifacts
                     if row.get("analytic") == analytic and row.get("requested", True)
                     and row.get("name") not in supplemental)
        if not rows or any(row.get("status") != "COMPLETE" for row in rows):
            return False
    return True


def _artifact_row(item) -> dict[str, object]:
    if isinstance(item, Mapping):
        return dict(item)
    files = getattr(item, "output_files", ())
    output_file = getattr(item, "output_file", None)
    if output_file:
        files = (*files, output_file)
    return {
        "name": getattr(item, "name", getattr(item, "analytic", "artifact")),
        "analytic": getattr(item, "analytic", ""),
        "requested": bool(getattr(item, "requested", True)),
        "status": getattr(item, "status", "UNSUPPORTED"),
        "output_files": tuple(files),
        "row_count": getattr(item, "row_count", None),
        "blockers": tuple(getattr(item, "blockers", ())),
    }


def incomplete_artifact_diagnostic(
    artifacts: Sequence[Mapping[str, object]],
    *,
    published_report_names: Sequence[str] = (),
) -> str:
    """Describe incomplete requested outputs from their authoritative rows.

    Output files remain published according to each artifact row. This text is
    only a presentation of the existing requested/status/output/blocker fields.
    """
    details = []
    published_names = set(published_report_names)
    for row in artifacts:
        if not row.get("requested", True):
            continue
        status = str(row.get("status", "UNSUPPORTED")).upper()
        if status in {"COMPLETE", "COMPUTED", "VERIFIED"}:
            continue
        name = str(row.get("name") or row.get("analytic") or "requested output")
        analytic = row.get("analytic")
        label = f"{name} ({analytic})" if analytic and analytic != name else name
        fields = [status]
        produced = row.get("output_files", ())
        if isinstance(produced, str):
            produced = (produced,)
        if not produced and name.startswith("analytic_output:"):
            output_name = name.partition("/")[2]
            if output_name in published_names:
                produced = (output_name,)
        if produced:
            fields.append("published: " + ", ".join(map(str, produced)))
        deferred = row.get("deferred_files", ())
        unavailable = row.get("unavailable_native_outputs", ())
        if isinstance(deferred, str):
            deferred = (deferred,)
        if isinstance(unavailable, str):
            unavailable = (unavailable,)
        if deferred:
            fields.append("deferred: " + ", ".join(map(str, deferred)))
        elif status == "DEFERRED" and name.startswith("analytic_output:"):
            output_name = name.partition("/")[2]
            if output_name and output_name not in published_names:
                fields.append("deferred: " + output_name)
        if unavailable:
            fields.append("not produced: " + ", ".join(map(str, unavailable)))
        blockers = row.get("blockers", ())
        if isinstance(blockers, str):
            blockers = (blockers,)
        if blockers:
            fields.append("reason: " + "; ".join(map(str, blockers)))
        details.append(f"{label} ({'; '.join(fields)})")
    if not details:
        return ""
    return "incomplete requested artifacts: " + "; ".join(details)


def original_cli_bundle_diagnostic(error, complete, artifacts, reports, manifest_name):
    if error:
        return error
    if complete:
        return ""
    detail = incomplete_artifact_diagnostic(
        artifacts, published_report_names=tuple(reports))
    if detail:
        return detail + f"; see {manifest_name}"
    return f"one or more requested analytics are unsupported or partial; see {manifest_name}"
