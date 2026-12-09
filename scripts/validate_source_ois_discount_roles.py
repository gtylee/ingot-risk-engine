"""Fresh native C++ ORE proof of distinct source OIS discount/projection roles."""
from pathlib import Path
import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from shutil import copytree
import subprocess
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market.build import build_market_from_snapshot
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve


QUOTES = {f"IR_SWAP/RATE/EUR/2D/1D/{term}": rate
          for term, rate in zip(("1Y", "5Y", "10Y"), (.03, .045, .05), strict=True)}


def stage_variant(fixture, case, discount_rate):
    """Alter only a new staged copy of the explicit synthetic source fixture."""
    src = case / "Input"
    copytree(fixture, src)

    config = ET.parse(src / "curveconfig.xml")
    curve = config.getroot().find("./YieldCurves/YieldCurve[CurveId='EUR1D']")
    curve.find("DiscountCurve").text = "EUR6M"
    segments = curve.find("Segments")
    for segment in tuple(segments):
        if segment.findtext("Type") != "OIS":
            segments.remove(segment)
        else:
            ET.SubElement(segment, "ProjectionCurve").text = "EUR1D"
            quotes = segment.find("Quotes")
            for item in tuple(quotes):
                if item.text not in QUOTES:
                    quotes.remove(item)
    config.write(src / "curveconfig.xml")

    conventions = ET.parse(src / "conventions.xml")
    ois = conventions.getroot().find("./OIS[Id='EUR-OIS-CONVENTIONS']")
    ois.find("SpotLag").text = "2"
    ois.find("FixedDayCounter").text = "A360"
    ois.find("PaymentLag").text = "2"
    ois.remove(ois.find("EOM"))
    ET.SubElement(ois, "FixedCalendar").text = "UK"
    ET.SubElement(ois, "RateCutoff").text = "7"
    conventions.write(src / "conventions.xml")

    market = src / "market_20160205_flat.txt"
    lines = []
    for line in market.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3:
            if fields[1] in QUOTES:
                fields[-1] = str(QUOTES[fields[1]])
            elif fields[1] == "ZERO/RATE/EUR/EUR6M/A360/1Y":
                fields[-1] = str(discount_rate)
        lines.append(" ".join(fields))
    market.write_text("\n".join(lines) + "\n")

    ore = ET.parse(src / "ore.xml")
    curves = ore.getroot().find("./Analytics/Analytic[@type='curves']")
    curves.find("Parameter[@name='active']").text = "Y"
    ET.SubElement(curves, "Parameter", name="outputTodaysMarketCalibration").text = "Y"
    ore.write(src / "ore.xml")
    return src, market


def run_native(binary, case):
    completed = subprocess.run([str(binary), "Input/ore.xml"], cwd=case,
                               capture_output=True, text=True, timeout=300)
    (case / "native.stdout").write_text(completed.stdout)
    (case / "native.stderr").write_text(completed.stderr)
    if completed.returncode:
        raise RuntimeError(completed.stdout[-2000:] + completed.stderr[-2000:])


def read_keyed(path, selected, key):
    with path.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if selected(row)]
    result = {key(row): row for row in rows}
    if not rows or len(result) != len(rows):
        raise ValueError(f"empty or duplicated native report entries in {path.name}")
    return result


def number(raw):
    value = float(raw)
    if not isfinite(value):
        raise ValueError("native report contains non-finite value")
    return value


def compare(case, src, market):
    # Ingestion is the explicit pricing scope; the native curves analytic
    # is enabled separately solely to obtain its independent calibration report.
    request = read_request(src / "ore.xml", analytic_scope=frozenset({"npv", "cashflow"}))
    snapshot = load_market_snapshot(request)
    ingot = build_market_from_snapshot(request, snapshot)
    closure = build_ore_helper_curve(
        asof=request.context.asof, curve_id="EUR1D",
        curve_config_file=src / "curveconfig.xml",
        conventions_file=src / "conventions.xml", market_file=market,
        dependency_curves={"EUR6M": ingot.forwarding_curves["EUR-EURIBOR-6M"]},
        capture_cashflows=True,
    )

    native_rows = read_keyed(
        case / "Output/todaysmarketcalibration.csv",
        lambda row: row["MarketObjectId"] == "EUR1D" and row["ResultId"] == "discountFactor",
        lambda row: (row["ResultKey2"], row["ResultKey1"]),
    )
    native = {key: number(row["ResultValue"]) for key, row in native_rows.items()}
    nodes = {(pillar.quote_key, str(pillar.maturity)):
             closure.curve.discount(ql.Date.from_date(pillar.maturity))
             for pillar in closure.pillars}
    assert len(nodes) == 3 and nodes.keys() == native.keys(), (nodes, native)
    df_max = max(abs(nodes[key] - native[key]) for key in nodes)
    assert df_max < 5.1e-9, (df_max, nodes, native)

    native_cf = read_keyed(
        case / "Output/todaysmarketcalibration_cashflows.csv",
        lambda row: row["MarketObjectId"] == "EUR1D",
        lambda row: (row["MdLabel"], int(row["LegNo"]), int(row["CashflowNo"])),
    )
    ingot_cf = {(group.quote_key, row.leg_no, row.cashflow_no): row
                for group in closure.cashflows for row in group.cashflows}
    assert len(ingot_cf) == 32 and ingot_cf.keys() == native_cf.keys()
    for key, row in ingot_cf.items():
        native_row = native_cf[key]
        for actual, expected in (
            (str(row.pay_date), native_row["PayDate"]),
            (str(row.accrual_start_date), native_row["AccrualStartDate"]),
            (str(row.accrual_end_date), native_row["AccrualEndDate"]),
            (str(row.fixing_date) if row.fixing_date else "#N/A", native_row["fixingDate"]),
            (row.currency, native_row["Currency"]),
            (row.flow_type, native_row["FlowType"]),
        ):
            assert actual == expected, (key, actual, expected)

    errors = {}
    for field, attr in (
        ("Amount", "amount"), ("DiscountFactor", "discount_factor"),
        ("Coupon", "coupon"), ("Accrual", "accrual"),
        ("AccruedAmount", "accrued_amount"), ("Notional", "notional"),
    ):
        errors[field] = max(abs(getattr(row, attr) - number(native_cf[key][field]))
                            for key, row in ingot_cf.items())
    errors["PresentValue"] = max(
        abs(row.amount * row.discount_factor - number(native_cf[key]["PresentValue"]))
        for key, row in ingot_cf.items())
    errors["fixingValue"] = max(
        abs(row.fixing_value - number(native_cf[key]["fixingValue"]))
        for key, row in ingot_cf.items() if row.fixing_value is not None)
    assert errors["Amount"] < 1e-4 and errors["DiscountFactor"] < 5.1e-11, errors
    assert errors["PresentValue"] < 1e-4 and errors["fixingValue"] < 5.1e-11, errors
    return {
        "df_max_error": df_max,
        "native_nodes": {key[1]: value for key, value in native.items()},
        "ingot_nodes": {key[1]: value for key, value in nodes.items()},
        "cashflows": len(ingot_cf),
        "cashflow_errors": errors,
        "staged_input_hashes": {p.name: sha256(p.read_bytes()).hexdigest()
                                for p in src.iterdir() if p.is_file()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--fixture", type=Path,
        default=Path(__file__).resolve().parents[1] / "tests/fixtures/eur_ois_bootstrap/Input")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    fixture = args.fixture.resolve()
    binary = args.ore.resolve(strict=True)

    results = {}
    for discount_rate in (.005, .12):
        case = workspace / str(discount_rate)
        src, market = stage_variant(fixture, case, discount_rate)
        run_native(binary, case)
        results[discount_rate] = compare(case, src, market)
    left, right = (r["staged_input_hashes"] for r in results.values())
    assert left.keys() == right.keys()
    assert {name for name in left if left[name] != right[name]} == {"market_20160205_flat.txt"}
    print(json.dumps({
        "native_executable_sha256": sha256(binary.read_bytes()).hexdigest(),
        "fixture_input_hashes": {p.name: sha256(p.read_bytes()).hexdigest()
                                 for p in fixture.iterdir() if p.is_file()},
        "variants": results,
    }, indent=2))


if __name__ == "__main__":
    main()
