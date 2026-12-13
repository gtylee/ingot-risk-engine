
from tests.fixtures.test_source_roots import NATIVE_ROOT
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.report_inputs.curvebuilding import (
    CURVEBUILDING_CASES,
    ORE_SOURCE_COMMIT,
    inspect_curvebuilding_curves_report,
)
from ingot.adapters.report_inputs.curvebuilding_source_candidates import build_direct_zero_candidate
from ingot.adapters.report_inputs.curvebuilding_source_contracts import _curve_nodes
from ingot.reports.curves import render_curves_csv
from ingot.ore_definitions.curves import UnsupportedCurvesReport


ENGINE_EXAMPLES = NATIVE_ROOT / 'Examples'

EXPECTED = {
    "ore_discountratio_eur.xml": (
        (
            "EUR",
            "GBP",
            "EUR-IN-USD",
            "GBP-IN-USD",
            "EUR-EURIBOR-3M",
            "GBP-LIBOR-3M",
            "GBP-LIBOR-6M",
            "GBP-SONIA",
            "USD-FedFunds",
            "USD-LIBOR-3M",
        ),
        10,
        0,
    ),
    "ore_consistency_ois.xml": (
        (
            "CHF",
            "EUR",
            "GBP",
            "JPY",
            "USD",
            "BANK_EUR_BORROW",
            "BANK_EUR_LEND",
            "BENCHMARK_EUR",
            "BOND_YIELD_EUR",
            "CHF-LIBOR-3M",
            "CHF-LIBOR-6M",
            "CHF-TOIS",
            "EUR-EONIA",
            "EUR-EURIBOR-12M",
            "EUR-EURIBOR-1M",
            "EUR-EURIBOR-3M",
            "EUR-EURIBOR-6M",
            "GBP-LIBOR-3M",
            "GBP-LIBOR-6M",
            "GBP-SONIA",
            "JPY-LIBOR-6M",
            "JPY-TONAR",
            "USD-FedFunds",
            "USD-LIBOR-3M",
            "USD-LIBOR-6M",
            "USD-SIFMA",
            "EUHICP",
            "EUHICPXT",
            "FRHICP",
            "UKRPI",
            "USCPI",
            "ZACPI",
            "BANK",
            "BOND_YIELD_EUR_OVER_OIS",
            "CPTY_A",
            "CPTY_B",
            "CPTY_C",
        ),
        37,
        0,
    ),
}


def _entrypoint(filename: str) -> Path:
    return ENGINE_EXAMPLES / "CurveBuilding" / "Input" / filename


def test_original_curvebuilding_requests_have_raw_builder_coverage():
    if not ENGINE_EXAMPLES.is_dir():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    assert ORE_SOURCE_COMMIT == "bf423b2bfe863914618ff8062a28c58038a0d0ab"
    assert CURVEBUILDING_CASES == (
        "CurveBuilding/ore_discountratio_eur.xml",
        "CurveBuilding/ore_consistency_ois.xml",
    )
    for filename, (computed_names, count, blocked_count) in EXPECTED.items():
        report = inspect_curvebuilding_curves_report(_entrypoint(filename))
        assert report.case_id == f"CurveBuilding/{filename}"
        assert report.asof == date(2016, 2, 5)
        assert report.selected_market_configuration == "default"
        assert report.request.output_file_name == "curves.csv"
        assert report.request.output_todays_market_calibration
        assert report.request.todays_market_calibration_precision == 8
        assert len(report.grid) == 240
        assert report.grid[0] == ("1M", date(2016, 3, 7))
        assert report.grid[11:14] == (
            ("1Y", date(2017, 2, 6)),
            ("1Y1M", date(2017, 3, 6)),
            ("1Y2M", date(2017, 4, 5)),
        )
        assert report.grid[-1] == ("20Y", date(2036, 2, 5))
        assert len(report.columns) == count
        assert report.computed_column_names == computed_names
        assert len(report.blocked_columns) == blocked_count
        assert report.complete_curves_csv_available == (blocked_count == 0)
        assert report.market_calibration_blocker
        assert not report.complete_original_request_available
        assert report.source_hashes
        for column in report.columns:
            if column.computed:
                assert len(column.values) == len(report.grid)
                assert column.source_hashes == report.source_hashes
                assert all(value > 0 for value in column.values)
            else:
                assert column.blocker
                assert not column.source_hashes
        if blocked_count:
            with pytest.raises(ValueError, match="complete curves.csv unavailable"):
                render_curves_csv(report.report_values)
        else:
            rows = render_curves_csv(report.report_values).splitlines()
            assert len(rows) == 241
            assert rows[0].split(",") == ["#Tenor", "Date", *(column.name for column in report.columns)]


def test_discountratio_default_configuration_uses_pinned_role_selector():
    if not _entrypoint("ore_discountratio_eur.xml").is_file():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    report = inspect_curvebuilding_curves_report(_entrypoint("ore_discountratio_eur.xml"))
    columns = {column.name: column for column in report.columns}
    assert columns["EUR"].reference == "Yield/EUR/EUR1D"
    assert columns["EUR"].computed
    assert columns["GBP"].reference == "Yield/GBP/GBP-IN-EUR"
    assert columns["GBP"].computed
    for name in (
        "EUR-IN-USD",
        "GBP-IN-USD",
        "GBP-LIBOR-3M",
        "GBP-LIBOR-6M",
        "GBP-SONIA",
    ):
        assert columns[name].computed
    assert "default" == report.selected_market_configuration


def test_discount_ratio_uses_the_configured_base_numerator_and_denominator():
    if not _entrypoint("ore_discountratio_eur.xml").is_file():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    report = inspect_curvebuilding_curves_report(_entrypoint("ore_discountratio_eur.xml"))
    columns = {column.name: column for column in report.columns}
    assert report.complete_curves_csv_available
    for index in range(len(report.grid)):
        expected = (
            columns["EUR"].values[index]
            * columns["GBP-IN-USD"].values[index]
            / columns["EUR-IN-USD"].values[index]
        )
        assert columns["GBP"].values[index] == pytest.approx(expected, abs=2e-14)


def test_consistency_ois_builds_secondary_and_source_selected_yield_curves():
    if not _entrypoint("ore_consistency_ois.xml").is_file():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    report = inspect_curvebuilding_curves_report(_entrypoint("ore_consistency_ois.xml"))
    columns = {column.name: column for column in report.columns}
    for name in (
        "BANK_EUR_BORROW",
        "BANK_EUR_LEND",
        "BENCHMARK_EUR",
        "BOND_YIELD_EUR",
        "EUR-EURIBOR-1M",
        "EUR-EURIBOR-12M",
        "USD-SIFMA",
        "GBP-SONIA",
        "GBP-LIBOR-3M",
        "GBP-LIBOR-6M",
        "CHF-TOIS",
        "CHF-LIBOR-3M",
        "CHF-LIBOR-6M",
        "JPY-TONAR",
        "JPY-LIBOR-6M",
        "BANK",
        "BOND_YIELD_EUR_OVER_OIS",
        "CPTY_A",
        "CPTY_B",
        "CPTY_C",
    ):
        assert columns[name].computed
        assert len(columns[name].values) == len(report.grid)
    residuals = {reference: (count, maximum)
                 for reference, count, maximum in report.helper_quote_residuals}
    for reference in (
        "Yield/CHF/CHF-IN-EUR",
        "Yield/GBP/GBP-IN-EUR",
        "Yield/EUR/EUR12M",
        "Yield/EUR/EUR1M",
        "Yield/EUR/BOND_YIELD_EUR",
        "Yield/USD/USDBMA",
    ):
        count, maximum = residuals[reference]
        assert count > 0
        assert maximum < 1e-8
    for reference, expected_count in (
        ("Default/USD/BANK_SR_USD", 7),
        ("Default/USD/CPTY_A_SR_USD", 11),
        ("Default/EUR/CPTY_C_SR_EUR", 1),
    ):
        count, maximum = residuals[reference]
        assert count == expected_count
        assert maximum < 1e-8
    assert columns["CPTY_A"].values == columns["CPTY_B"].values
    assert all(value == 1.0 for value in columns["CPTY_C"].values)
    benchmark = columns["BOND_YIELD_EUR_OVER_OIS"].values
    assert all(0 < value <= 1 for value in benchmark)
    assert all(left >= right for left, right in zip(benchmark, benchmark[1:]))
    assert not report.blocked_columns
    # Native ORE reportwriter samples index fixing levels, not zero rates.
    native_levels = {
        "EUHICP": (100.49542707552582, 101.35346853094259, 133.56629815495876),
        "EUHICPXT": (100.569324791836, 101.44620502613569, 133.468689009614),
        "FRHICP": (100.01341773826728, 100.48328202732793, 134.7944325772563),
        "UKRPI": (262.0950024436228, 268.51816989739484, 481.8458321455867),
        "USCPI": (239.02506016858572, 241.8175414048495, 344.72298171754153),
        "ZACPI": (116.77815425368081, 117.7752194968725, 155.20731861073372),
    }
    for name, targets in native_levels.items():
        column = columns[name]
        assert column.role == "inflation"
        assert tuple(column.values[i] for i in (0, 11, 239)) == pytest.approx(targets, rel=0, abs=1e-11)
        count, maximum = residuals[column.reference]
        assert count > 0 and maximum < 1e-11
    assert dict(report.source_hashes)["fixingsFile"]


def test_consistency_ois_nominal_yield_digest_tracks_bma_period_correction():
    if not _entrypoint("ore_consistency_ois.xml").is_file():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    report = inspect_curvebuilding_curves_report(_entrypoint("ore_consistency_ois.xml"))
    noncredit = [column for column in report.columns if column.computed and column.role in {"discount", "yield", "index"}]
    fixtures = Path(__file__).resolve().parents[3] / "fixtures"
    snapshot = (fixtures / "ore_curvebuilding_nominal_yields.json").read_bytes()
    provenance = json.loads(
        (fixtures / "ore_curvebuilding_nominal_yields_provenance.json").read_text())
    # The old bitwise computed-output assertion now authenticates the exact
    # historical values fixture. It is the same 6,240-value payload, not a
    # rebaseline for the differing Linux JSON digest.
    assert sha256(snapshot).hexdigest() == provenance["payload_sha256"] == (
        "4e5cc6485861d10927515790b0a5e70ebcc94cec3a85e2c3c94f03b9e9946c52")
    assert provenance["original_ore_source_commit"] == ORE_SOURCE_COMMIT
    assert dict(report.source_hashes) == provenance["source_hashes"]
    grid = [(label, day.isoformat()) for label, day in report.grid]
    assert sha256(json.dumps(grid, separators=(",", ":")).encode()).hexdigest() == (
        provenance["grid_sha256"])
    assert [list((column.name, column.role, column.reference)) for column in noncredit] == (
        provenance["columns"])

    expected = json.loads(snapshot)
    assert len(noncredit) == len(expected) == 26
    assert len(report.grid) == provenance["points_per_column"] == 240
    # Use the existing independently verified native CurveBuilding tolerance,
    # not exact floating-point JSON bytes. The pre-correction USD-SIFMA
    # weekly-vs-quarterly bug was 6.259e-4 at 20Y, vastly larger than 1e-12.
    assert provenance["absolute_discount_factor_tolerance"] == 1e-12
    for column, (name, reference, values) in zip(noncredit, expected, strict=True):
        assert (column.name, column.reference) == (name, reference)
        assert len(column.values) == len(values) == 240
        np.testing.assert_allclose(column.values, values, rtol=0, atol=1e-12,
                                   equal_nan=False, err_msg=f"{name} ({reference})")


def test_direct_zero_builder_fails_closed_for_unsupported_interpolation():
    if not ENGINE_EXAMPLES.is_dir():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    input_dir = ENGINE_EXAMPLES / "Input"
    curve_nodes = _curve_nodes((input_dir / "curveconfig.xml").read_bytes())
    node = ET.fromstring(ET.tostring(curve_nodes["BOND_YIELD_EUR"]))
    ET.SubElement(node, "InterpolationMethod").text = "Linear"
    with pytest.raises(UnsupportedCurvesReport, match="Discount/LogLinear"):
        build_direct_zero_candidate(
            "BOND_YIELD_EUR",
            node,
            conventions_path=input_dir / "conventions.xml",
            market_data_path=input_dir / "market_20160205.txt",
            asof=date(2016, 2, 5),
        )


def test_curvebuilding_entrypoint_and_source_identity_fail_closed(tmp_path):
    source = _entrypoint("ore_discountratio_eur.xml")
    if not source.is_file():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    altered = tmp_path / "CurveBuilding" / "Input" / source.name
    altered.parent.mkdir(parents=True)
    altered.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(UnsupportedCurvesReport, match="modified or unsupported CurveBuilding source"):
        inspect_curvebuilding_curves_report(altered)

    unrelated = tmp_path / "Other" / "Input" / source.name
    unrelated.parent.mkdir(parents=True)
    unrelated.write_bytes(source.read_bytes())
    with pytest.raises(UnsupportedCurvesReport, match="outside the two pinned"):
        inspect_curvebuilding_curves_report(unrelated)


def test_coverage_types_reject_unsubstantiated_values_and_empty_blockers():
    from ingot.adapters.report_inputs.curvebuilding import CurveBuildingColumn

    with pytest.raises(ValueError, match="computed curves column"):
        CurveBuildingColumn("discount", "EUR", "Yield/EUR/EUR1D", (1.0,), (), "")
    with pytest.raises(ValueError, match="blocked curves column"):
        CurveBuildingColumn(
            "credit", "BANK", "Default/EUR/BANK", None, (("ore.xml", "0" * 64),), "unbuilt"
        )


def test_inflation_missing_source_nominal_dependency_is_explicit():
    from ingot.adapters.report_inputs.curvebuilding_inflation import build_inflation_series

    source = ENGINE_EXAMPLES / "Input"
    if not source.is_dir():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    reference = "Inflation/ZACPI/ZACPI_ZC_Swaps"
    series = build_inflation_series(
        (("inflation", "ZACPI", reference),),
        curve_config=(source / "curveconfig.xml").read_bytes(),
        conventions=(source / "conventions.xml").read_bytes(),
        market_data_path=source / "market_20160205.txt",
        fixing_data=(source / "fixings_20160205.txt").read_bytes(),
        yields={}, asof=date(2016, 2, 5), grid=(("1Y", date(2017, 2, 6)),),
        provenance="raw-source-missing-nominal",
    )
    assert not series.values and not series.residuals and not series.calibrations
    assert "selected inflation nominal dependency 'Yield/EUR/EUR1D' is unavailable" in series.blockers[reference]
