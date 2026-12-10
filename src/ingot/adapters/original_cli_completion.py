"""Completion predicates shared by original report publication."""

from collections.abc import Mapping, Sequence


def core_analytics_complete(
    requested_analytics: Sequence[str], artifacts: Sequence[Mapping[str, object]],
) -> bool:
    core = set(requested_analytics) & {"npv", "cashflow", "simulation", "xva"}
    return bool(core) and all(
        any(row.get("analytic") == analytic and row.get("requested", True)
            and row.get("name") not in {"additional_results", "market_calibration"}
            and row.get("status") == "COMPLETE" for row in artifacts)
        for analytic in core)
