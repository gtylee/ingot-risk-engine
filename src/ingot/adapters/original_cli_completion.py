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


def _artifact_names(value: object) -> tuple[str, ...]:
    """Read scalar or sequence metadata from the existing artifact rows."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(map(str, value)) if isinstance(value, Sequence) else (str(value),)


def incomplete_artifact_diagnostic(
    artifacts: Sequence[Mapping[str, object]],
    *,
    published_report_names: Sequence[str] = (),
) -> str:
    """Describe incomplete requested artifacts without inventing published files."""
    details = []
    published_names = set(published_report_names)
    for row in artifacts:
        if not row.get("requested", True):
            continue
        status = str(row.get("status", "UNSUPPORTED")).upper()
        if status == "COMPLETE":
            continue
        name = str(row.get("name") or row.get("analytic") or "requested output")
        analytic = row.get("analytic")
        label = f"{name} ({analytic})" if analytic and analytic != name else name
        expected = _artifact_names(row.get("output_files"))
        if not expected and name.startswith("analytic_output:"):
            filename = name.partition("/")[2]
            if filename:
                expected = (filename,)
        # Some unsupported artifacts list the *expected* output filename in
        # output_files. Only names actually in this generation may be called
        # published, even if an old file of the same name still exists.
        produced = tuple(dict.fromkeys(file for file in expected if file in published_names))
        absent = tuple(file for file in expected if file not in published_names)
        blockers = _artifact_names(row.get("blockers"))
        deferred = _artifact_names(row.get("deferred_files"))
        if status == "DEFERRED":
            deferred = (*deferred, *absent)
        deferred = tuple(dict.fromkeys(file for file in deferred if file not in published_names))
        unavailable = _artifact_names(row.get("unavailable_native_outputs"))
        unavailable = tuple(dict.fromkeys(file for file in (*unavailable, *absent)
                                           if file not in published_names and file not in deferred))
        # COMPUTED and VERIFIED are successful per-trade/evidence rows, not
        # missing outputs in their own right. A contradiction still needs
        # explaining; completion rules themselves remain untouched.
        if (status in {"COMPUTED", "VERIFIED"} and not any((blockers, deferred, unavailable))):
            continue
        fields = [status]
        if produced:
            fields.append("published: " + ", ".join(produced))
        if deferred:
            fields.append("deferred: " + ", ".join(deferred))
        if unavailable:
            fields.append("not produced: " + ", ".join(unavailable))
        if blockers:
            fields.append("reason: " + "; ".join(blockers))
        details.append(f"{label} ({'; '.join(fields)})")
    return "incomplete requested artifacts: " + "; ".join(details) if details else ""


def original_cli_bundle_diagnostic(
    error: str | None, complete: bool, artifacts: Sequence[Mapping[str, object]],
    reports: Mapping[str, object], manifest_name: str,
) -> str:
    if error:
        return error
    if complete:
        return ""
    detail = incomplete_artifact_diagnostic(artifacts, published_report_names=tuple(reports))
    if detail:
        return detail + f"; see {manifest_name}"
    return f"one or more requested analytics are unsupported or partial; see {manifest_name}"
