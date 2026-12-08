import csv
from io import StringIO
from pathlib import Path

import pytest

from ingot.adapters.report_inputs.exposure_capfloor_reports import (
    COMPLETE,
    UNSUPPORTED,
    build_exposure_capfloor_deterministic_reports,
)


ORE = Path(
    "/private/tmp/pythonore-native-coverage-20261204-final/"
    "exposure_capfloor_xva/native/Examples/Exposure/Input/ore_capfloor.xml"
)


@pytest.fixture(scope="module")
def bundle():
    if not ORE.exists():
        pytest.skip("pinned original Exposure source unavailable")
    return build_exposure_capfloor_deterministic_reports(ORE)


def test_original_capfloor_bundle_closes_deterministic_outputs_and_lists_gaps(bundle):
    assert set(bundle.reports) == {"npv.csv", "flows.csv", "additional_results.csv", "curves_supported.csv", "curves_coverage.csv"}
    assert bundle.requested_analytics == ("npv", "cashflow", "curves", "simulation", "xva")
    assert bundle.source_entrypoint_sha256 and len(bundle.market_source_sha256) >= 8
    assert len(bundle.valuation_digest) == 64
    assert not bundle.requested_artifacts_complete

    statuses = {artifact.name: artifact for artifact in bundle.artifacts}
    assert statuses["npv"].status == COMPLETE
    assert statuses["npv"].output_files == ("npv.csv",)
    assert statuses["npv"].row_count == 3
    assert statuses["additional_results"].status == COMPLETE
    assert statuses["additional_results"].output_files == ("additional_results.csv",)
    assert statuses["additional_results"].row_count == 1624
    assert statuses["cashflow"].status == COMPLETE
    assert statuses["cashflow"].row_count == 129

    assert statuses["curves"].status == UNSUPPORTED
    assert len(statuses["curves"].blockers) == 6
    assert statuses["market_calibration"].status == UNSUPPORTED
    assert "calibration companion" in statuses["market_calibration"].blockers[0]
    assert statuses["simulation"].status == UNSUPPORTED
    assert statuses["simulation"].output_files == ("cube.csv.gz", "scenariodata.csv.gz")
    assert statuses["xva"].status == UNSUPPORTED
    assert statuses["xva"].output_files == ("rawcube.csv", "netcube.csv")
    assert bundle.curve_coverage is not None
    assert len(bundle.curve_coverage.supported_column_names) == 31
    assert len(bundle.curve_coverage.blocked_columns) == 6


def test_typed_npv_and_cashflow_rows_use_the_ordinary_pricing_ledger(bundle):
    npv_rows = list(csv.DictReader(StringIO(bundle.reports["npv.csv"])))
    assert [row["#TradeId"] for row in npv_rows] == ["cap_01", "collar_02", "floor_01"]
    npv = {row["#TradeId"]: row for row in npv_rows}
    assert float(npv["cap_01"]["NPV"]) == pytest.approx(-33040.494949, abs=5e-7)
    assert float(npv["collar_02"]["NPV"]) == pytest.approx(15057.995443, abs=5e-7)
    assert float(npv["floor_01"]["NPV"]) == pytest.approx(17982.499506, abs=5e-7)
    assert float(npv["cap_01"]["NPV(Base)"]) == pytest.approx(-29179.029696, abs=5e-7)

    flows = list(csv.DictReader(StringIO(bundle.reports["flows.csv"])))
    assert len(flows) == 129
    assert [row["#TradeId"] for row in flows[:2]] == ["cap_01", "cap_01"]
    first = flows[0]
    assert (first["CashflowNo"], first["LegNo"], first["FlowType"],
            first["fixingDate"], first["PayDate"], first["Notional"]) == (
        "6", "0", "Interest", "2015-12-21", "2016-03-23", "-1000000.0000",
    )
    cashflow_pv = {}
    for row in flows:
        cashflow_pv[row["#TradeId"]] = (
            cashflow_pv.get(row["#TradeId"], 0.0) + float(row["PresentValue"])
        )
    assert cashflow_pv["cap_01"] == pytest.approx(float(npv["cap_01"]["NPV"]), abs=1e-6)
    assert cashflow_pv["floor_01"] == pytest.approx(float(npv["floor_01"]["NPV"]), abs=1e-6)
    # Pinned ORE represents a collar through a payer Swap leg and applies its
    # trade multiplier to the instrument NPV, so the flow ledger has the other sign.
    assert cashflow_pv["collar_02"] == pytest.approx(-float(npv["collar_02"]["NPV"]), abs=1e-6)


def test_capfloor_bundle_does_not_mix_supplied_path_marks_into_deterministic_files(bundle):
    assert "ordinary deterministic" in bundle.scope
    assert all("cube" not in filename and "scenario" not in filename
               for filename in bundle.reports)
