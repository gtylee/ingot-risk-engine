"""Compare independent native ORE artifacts to a raw-only linear LGM run.

Run native ORE separately on a read-only copy of the same raw inputs. This
script never reads reference outputs until INGOT's valuation has finished.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import math
import json

import numpy as np

from ingot.adapters.report_inputs.exposure_linear_lgm_xva import (
    build_original_exposure_linear_lgm_xva,
)
from ingot.adapters.report_inputs.exposure_linear_lgm_reports import (
    render_original_exposure_linear_lgm_reports,
)


def compare(run, native: Path) -> dict:
    """Check full seeded path cube and all computed credit/funding fields."""
    cube = run.discounted_cube
    candidate = {name: np.asarray(values, dtype=np.float32).T
                 for name, values in zip(cube.trade_ids, cube.values)}
    seen = set()
    errors = {k: [] for k in candidate}
    with (native / "rawcube.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = row["#Id"]
            i, sample, depth = int(row["DateIndex"]), int(row["Sample"]), int(row["Depth"])
            j = sample - 1 if i else 0
            coordinate = (key, i, j)
            if (key not in candidate or depth != 0 or coordinate in seen
                    or not 0 <= i < len(cube.dates) or row["Date"] != cube.dates[i].isoformat()
                    or (sample != 0 if i == 0 else not 1 <= sample <= len(cube.path_ids))):
                raise ValueError(f"native cube coordinate differs from candidate: {row}")
            seen.add(coordinate)
            value = candidate[key][i,j]
            expected = float(row["Value"])
            error = abs(float(value) - expected)
            ulp = abs(float(np.spacing(value)))
            if error > max(ulp, abs(float(np.spacing(np.float32(expected))))) + 5.1e-5:
                raise ValueError(f"native cube exceeds float32/CSV bound: {coordinate}, {error}")
            errors[key].append(error)
    expected_count = len(candidate) * (1 + (len(cube.dates)-1) * len(cube.path_ids))
    if len(seen) != expected_count:
        raise ValueError("native cube coverage differs from candidate complete path grid")

    credit_errors = {}
    with (native / "xva.csv").open() as stream:
        for row in csv.DictReader(stream):
            trade, net = row["#TradeId"], row["NettingSetId"]
            credit = run.adjustments_by_trade[trade] if trade else run.adjustments_by_netting_set[net]
            funding = run.funding_by_trade[trade] if trade else run.funding_by_netting_set[net]
            for field, value in {"CVA": credit.cva, "DVA": credit.dva, **funding}.items():
                if format(value, ".2f") != format(float(row[field]), ".2f"):
                    # Currency reporting tolerance, not an unconstrained relative test.
                    if abs(value - float(row[field])) > 0.0100001:
                        raise ValueError(f"native {field} differs at reporting precision: {trade or net}")
                credit_errors[f"{trade or net}:{field}"] = value - float(row[field])
    generated = run.source.calibrated_run.generated_paths
    reports = render_original_exposure_linear_lgm_reports(run)
    report_differences = {}
    # Profile formatting and netting float32/averaging may differ independently
    # from path/credit parity. Expose residuals rather than declaring report pass.
    for name, output in reports.items():
        if not name.startswith("exposure_"):
            continue
        reference = native / name
        if not reference.is_file():
            continue
        rows = list(csv.DictReader(output.splitlines()))
        with reference.open() as stream:
            expected = list(csv.DictReader(stream))
        if len(rows) != len(expected):
            report_differences[name] = "different row counts"
            continue
        by_column = {}
        for row, other in zip(rows, expected, strict=True):
            if tuple(row) != tuple(other) or row["Date"] != other["Date"]:
                raise ValueError(f"native profile schema/date differs: {name}")
            for column in tuple(row)[2:]:
                err = abs(float(row[column]) - float(other[column]))
                by_column[column] = max(by_column.get(column, 0.0), err)
        report_differences[name] = by_column
    return {
        "path_count": len(cube.path_ids), "future_dates": len(cube.dates)-1,
        "seed": generated.stream_seed, "full_factor_order": generated.full_factor_order,
        "cube_rows": expected_count, "cube_errors": {
            key: {"max_abs": max(values), "rmse": math.sqrt(sum(v*v for v in values)/len(values))}
            for key, values in errors.items()},
        "native_credit_funding_max_abs_before_rounding": max(map(abs, credit_errors.values())),
        "native_profile_max_absolute_differences": report_differences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ore_xml", type=Path)
    parser.add_argument("native_output", type=Path)
    args = parser.parse_args()
    run = build_original_exposure_linear_lgm_xva(args.ore_xml)
    print(json.dumps(compare(run, args.native_output), indent=2))


if __name__ == "__main__":
    main()
