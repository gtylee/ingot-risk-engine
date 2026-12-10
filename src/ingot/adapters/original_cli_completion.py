"""Completion predicates shared by original report publication."""

from collections.abc import Mapping, Sequence


def core_analytics_complete(
    requested_analytics: Sequence[str], artifacts: Sequence[Mapping[str, object]],
) -> bool:
    # Every requested analytic is economically required unless it is one of
    # the explicitly supplemental report families. Unknown requested types
    # remain required, so a newly supported analytic cannot silently make an
    # incomplete request look complete.
    supplemental = {"additional_results", "market_calibration", "curves"}
    required = set(requested_analytics) - supplemental
    return bool(required) and all(
        any(row.get("analytic") == analytic and row.get("requested", True)
            and row.get("name") not in {"additional_results", "market_calibration"}
            and row.get("status") == "COMPLETE" for row in artifacts)
        for analytic in required)
