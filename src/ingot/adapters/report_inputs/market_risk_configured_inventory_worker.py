"""Private process entry for the configured factor metadata report."""
from __future__ import annotations

import sys
from pathlib import Path

from ingot.adapters.report_inputs.market_risk_configured_inventory import (
    _render_configured_factor_inventory,
)
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import (
    LinearZeroPolicy, ORESensitivityCurveSelection,
)


def main(argv: list[str] | None = None) -> int:
    values = sys.argv[1:] if argv is None else argv
    if (len(values) != 5 or values[1] not in {"0", "1"}
            or values[2] not in {"0", "1"}):
        sys.stderr.write(
            "usage: worker ORE_XML ALLOW_SEPARATE_ENGINE REQUIRE_SELECTED_SOURCES PACKAGE_ROOT CURVE_SELECTION\n")
        return 2
    actual_root = Path(__file__).resolve().parents[3]
    try:
        expected_root = Path(values[3]).resolve(strict=True)
    except OSError:
        sys.stderr.write("worker package origin does not match the parent package\n")
        return 3
    if actual_root != expected_root:
        sys.stderr.write("worker package origin does not match the parent package\n")
        return 3
    selection = None
    if values[4]:
        try:
            digest, interpolation, extrapolation, policy = values[4].split("|")
            selection = ORESensitivityCurveSelection(
                digest, interpolation, extrapolation, LinearZeroPolicy(policy))
        except (ValueError, TypeError):
            sys.stderr.write("worker received an invalid typed curve selection\n")
            return 4
    report = _render_configured_factor_inventory(
        Path(values[0]), allow_separate_sensitivity_engine=values[1] == "1",
        require_selected_sources=values[2] == "1", curve_selection=selection)
    sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
