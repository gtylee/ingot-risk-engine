import csv
from datetime import date
from pathlib import Path

import pytest

from ingot.domain import (
    CompiledCashflow, PricingResult, PricedCashflow, Swap, SwapLeg, TradeValuation,
    ValuationContext,
)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, _maturity_time
from ingot.reports.ore_csv import write_reports


def sample_result():
    context = ValuationContext(date(2025, 1, 2), "EUR")
    leg = SwapLeg(True, "EUR", 1_000_000.0, "fixed", date(2025, 1, 2), date(2026, 1, 2),
                  "1Y", "TARGET", "Following", "ModifiedFollowing", "Actual/365(Fixed)", fixed_rate=0.03)
    trade = Swap("S1", "BANK", "NS1", (leg,))
    flow = CompiledCashflow("S1", 0, 1, date(2026, 1, 2), date(2025, 1, 2), date(2026, 1, 2),
                            1.0, 1_000_000.0, -0.03, True, "EUR", 0.97)
    priced = PricedCashflow(flow, -30_000.0, -29_100.0)
    valuation = TradeValuation(
        "S1", -29_100.0, "EUR", -29_100.0, 1_000_000.0, "EUR", 1_000_000.0,
        date(2026, 1, 2),
    )
    return PricingResult(context, (trade,), (priced,), {"S1": -29_100.0}, (valuation,))


def test_native_ore_report_headers_and_calculated_rows(tmp_path):
    write_reports(sample_result(), tmp_path, {"npv": "npv.csv", "cashflow": "flows.csv"})
    with (tmp_path / "npv.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == NPV_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["#TradeId"] == "S1"
    assert rows[0]["NPV"] == rows[0]["NPV(Base)"] == "-29100"
    with (tmp_path / "flows.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == FLOW_COLUMNS
        flows = list(reader)
    assert len(flows) == 1
    assert flows[0]["Amount"] == "-30000.0000"
    assert flows[0]["Type"] == "Swap"
    assert flows[0]["FlowType"] == "Interest"
    assert flows[0]["PresentValue"] == "-29100"
    assert flows[0]["fixingDate"] == "#N/A"
    assert flows[0]["EffectiveFloorVolatility"] == "#N/A"
    assert flows[0]["EffectiveCapVolatility"] == "#N/A"


def test_csv_separator_is_applied_with_csv_quoting_and_default_bytes_stay_identical(tmp_path):
    from dataclasses import replace
    from io import StringIO

    from ingot.reports.ore_csv import render_report_contents

    result = sample_result()
    default = render_report_contents(result, {"npv": "npv.csv", "cashflow": "flows.csv"})
    explicit_comma = render_report_contents(
        result, {"npv": "npv.csv", "cashflow": "flows.csv"}, csv_separator=",")
    assert explicit_comma == default

    trade = replace(result.trades[0], counterparty="BANK;A")
    delimited = replace(result, trades=(trade,))
    semicolon = render_report_contents(
        delimited, {"npv": "npv.csv", "cashflow": "flows.csv"}, csv_separator=";")
    assert semicolon["npv.csv"].splitlines()[0] == ";".join(NPV_COLUMNS)
    npv_rows = list(csv.DictReader(StringIO(semicolon["npv.csv"]), delimiter=";"))
    assert len(npv_rows) == 1
    assert npv_rows[0]["CounterParty"] == "BANK;A"
    flow_rows = list(csv.DictReader(StringIO(semicolon["flows.csv"]), delimiter=";"))
    assert len(flow_rows) == 1
    assert flow_rows[0]["#TradeId"] == "S1"

    output = tmp_path / "semicolon"
    write_reports(delimited, output, {"npv": "npv.csv"}, csv_separator=";")
    assert (output / "npv.csv").read_text().splitlines()[1].endswith('"BANK;A"')

    custom_na = render_report_contents(
        result, {"npv": "npv.csv", "cashflow": "flows.csv"}, report_na_string="NA")
    assert "#N/A" not in custom_na["flows.csv"]
    assert "NA" in custom_na["flows.csv"]


def test_native_maturity_time_uses_actual_actual_isda():
    assert _maturity_time(date(2016, 2, 5), date(2036, 3, 3)) == pytest.approx(20.07377049180328)


def test_unsupported_report_fails_before_creating_output(tmp_path):
    output = tmp_path / "not-yet-created"
    with pytest.raises(ValueError, match="unsupported report"):
        write_reports(sample_result(), output, {"npv": "npv.csv", "xva": "xva.csv"})
    assert not output.exists()


def test_npv_report_requires_explicit_typed_valuation():
    result = sample_result()
    unvalued = PricingResult(result.context, result.trades, result.cashflows, result.npvs)
    with pytest.raises(ValueError, match="missing typed valuation"):
        write_reports(unvalued, Path("unused"), {"npv": "npv.csv"})


def test_report_path_traversal_rejected_before_writing(tmp_path):
    with pytest.raises(ValueError, match="stay within"):
        write_reports(sample_result(), tmp_path, {"npv": "../escape.csv"})
    assert list(tmp_path.iterdir()) == []


def test_new_nested_reports_match_rendered_bytes_and_mode(tmp_path):
    import stat

    from ingot.reports.ore_csv import (
        render_pricing_result_cashflow_csv, render_pricing_result_npv_csv,
    )

    output = tmp_path / "new-output"
    result = sample_result()
    assert write_reports(result, output, {
        "npv": "pricing/daily/price.csv", "flows": "cashflows/flows.csv",
    }) is None
    expected = {
        "pricing/daily/price.csv": render_pricing_result_npv_csv(result),
        "cashflows/flows.csv": render_pricing_result_cashflow_csv(result),
    }
    assert {str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()} == set(expected)
    for name, content in expected.items():
        path = output / name
        assert path.read_bytes() == content.encode("utf-8")
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("existing, failure", [(False, "publish"), (True, "publish"), (True, "backup")])
def test_second_replace_failure_restores_previous_files(tmp_path, monkeypatch, existing, failure):
    import stat

    from ingot.reports import publication

    reports = {"npv": "prices.csv", "cashflow": "nested/flows.csv"}
    old = {"notes.txt": b"user file", "nested/notes.txt": b"nested user file"}
    if existing:
        old.update({"prices.csv": b"prior prices\r\n", "nested/flows.csv": b"prior flows\n"})
    for name, content in old.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        path.chmod(0o640)

    original_replace = publication.os.replace
    count = 0

    def failing_replace(source, target):
        nonlocal count
        is_publication = Path(source).name == "new"
        is_backup = Path(target).parent.name == "previous"
        if (failure == "publish" and is_publication) or (failure == "backup" and is_backup):
            count += 1
            if count == 2:
                raise OSError("injected second replace failure")
        return original_replace(source, target)

    monkeypatch.setattr(publication.os, "replace", failing_replace)
    with pytest.raises(OSError, match="injected second replace failure"):
        write_reports(sample_result(), tmp_path, reports)
    assert count == 2
    assert {str(p.relative_to(tmp_path)): p.read_bytes()
            for p in tmp_path.rglob("*") if p.is_file()} == old
    assert not list(tmp_path.rglob(".ingot-csv-*"))
    assert all(stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o640 for name in old)


def test_failed_csv_rollback_keeps_named_recovery_copies(tmp_path, monkeypatch):
    from ingot.reports import publication

    prior = {"npv.csv": b"prior prices", "flows.csv": b"prior flows"}
    for name, content in prior.items():
        (tmp_path / name).write_bytes(content)
    sentinel = tmp_path / "user.txt"
    sentinel.write_bytes(b"user file")
    original_replace = publication.os.replace

    def failing_replace(source, target):
        source, target = Path(source), Path(target)
        if (source.name == "new" and target.name == "flows.csv"
                or source.parent.name == "previous"):
            raise OSError("injected publication and rollback failure")
        return original_replace(source, target)

    monkeypatch.setattr(publication.os, "replace", failing_replace)
    with pytest.raises(RuntimeError, match="recover the previous generation"):
        write_reports(sample_result(), tmp_path, {"npv": "npv.csv", "flows": "flows.csv"})
    assert not any((tmp_path / name).exists() for name in prior)
    assert sentinel.read_bytes() == b"user file"
    assert {path.name: path.read_bytes()
            for path in tmp_path.glob(".ingot-csv-*/previous/*")} == prior


def test_swap_csv_populates_accrued_without_changing_cashflow_identity_or_pv():
    from dataclasses import replace
    from io import StringIO

    from ingot.reports.ore_csv import (
        render_pricing_result_cashflow_csv, render_pricing_result_npv_csv,
    )

    base = sample_result()
    (priced,) = base.cashflows
    base = replace(base, cashflows=(replace(priced, flow=replace(priced.flow, coupon=0.03)),))
    seasoned = replace(base, context=ValuationContext(date(2025, 7, 2), "EUR"))
    def parse(result):
        return list(csv.DictReader(StringIO(render_pricing_result_cashflow_csv(result))))

    (original,), (accrued,) = parse(base), parse(seasoned)
    assert original.pop("AccruedAmount") == "0"
    # This report retains the signed, already-valued coupon from the passed result.
    assert float(accrued.pop("AccruedAmount")) == pytest.approx(-30_000 * 181 / 365, abs=1e-9)
    assert accrued == original
    assert list(csv.DictReader(StringIO(render_pricing_result_npv_csv(seasoned))))[0]["NPV"] == "-29100"
