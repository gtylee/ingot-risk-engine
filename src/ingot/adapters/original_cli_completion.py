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
