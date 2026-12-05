from datetime import date
from pathlib import Path

import pytest

from ingot.reports.curvebuilding import (
    CURVEBUILDING_CASES,
    ORE_SOURCE_COMMIT,
    inspect_curvebuilding_curves_report,
)
from ingot.reports.ore_curves_request import UnsupportedCurvesReport


ENGINE_EXAMPLES = Path("/private/tmp/engine-ore-diag-bf4232/Examples")

EXPECTED = {
    "ore_discountratio_eur.xml": (
        ("EUR", "EUR-EURIBOR-3M", "USD-FedFunds", "USD-LIBOR-3M"),
        10,
    ),
    "ore_consistency_ois.xml": (
        (
            "EUR",
            "USD",
            "EUR-EONIA",
            "EUR-EURIBOR-3M",
            "EUR-EURIBOR-6M",
            "USD-FedFunds",
            "USD-LIBOR-3M",
            "USD-LIBOR-6M",
        ),
        37,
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
    for filename, (computed_names, count) in EXPECTED.items():
        report = inspect_curvebuilding_curves_report(_entrypoint(filename))
        assert report.case_id == f"CurveBuilding/{filename}"
        assert report.asof == date(2016, 2, 5)
        assert report.selected_market_configuration == "default"
        assert report.request.output_file_name == "curves.csv"
        assert report.request.output_todays_market_calibration
        assert report.request.todays_market_calibration_precision == 8
        assert len(report.grid) == 240
        assert report.grid[0] == ("1M", date(2016, 3, 7))
        assert report.grid[-1] == ("240M", date(2036, 2, 5))
        assert len(report.columns) == count
        assert report.computed_column_names == computed_names
        assert len(report.blocked_columns) == count - len(computed_names)
        assert report.market_calibration_blocker
        assert not report.complete_curves_csv_available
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
        with pytest.raises(UnsupportedCurvesReport, match="complete selected"):
            report.render_curves_csv()


def test_discountratio_default_configuration_uses_pinned_role_selector():
    if not _entrypoint("ore_discountratio_eur.xml").is_file():
        pytest.skip("pinned raw ORE source checkout is unavailable")
    report = inspect_curvebuilding_curves_report(_entrypoint("ore_discountratio_eur.xml"))
    columns = {column.name: column for column in report.columns}
    assert columns["EUR"].reference == "Yield/EUR/EUR1D"
    assert columns["EUR"].computed
    assert columns["GBP"].reference == "Yield/GBP/GBP-IN-EUR"
    assert not columns["GBP"].computed
    assert "default" == report.selected_market_configuration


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
    from ingot.reports.curvebuilding import CurveBuildingColumn

    with pytest.raises(ValueError, match="computed curves column"):
        CurveBuildingColumn("discount", "EUR", "Yield/EUR/EUR1D", (1.0,), (), "")
    with pytest.raises(ValueError, match="blocked curves column"):
        CurveBuildingColumn(
            "credit", "BANK", "Default/EUR/BANK", None, (("ore.xml", "0" * 64),), "unbuilt"
        )
