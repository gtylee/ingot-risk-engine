from datetime import date

import pytest

from ingot.exposure.kernels import DeflatedExposureProfiles, ExposureProfiles
from ingot.reports.exposure import rows_from_deflated_profile, rows_from_raw_profile
from ingot.reports.exposure_xva import render_exposure_xva_bundle
from ingot.reports.xva import XVA_FIELDS, XvaRow
from ingot.scenario_identity import ScenarioIdentity


def test_typed_exposure_and_xva_rows_are_serialized_by_shared_report_layer():
    dates = (date(2020, 1, 1), date(2021, 1, 1))
    identity = ScenarioIdentity(
        "report-test", "EUR", "EUR", "LGM", dates[0],
        "Actual/Actual (ISDA)", (0, 1),
    )
    profile = DeflatedExposureProfiles(
        dates, (10.0, 20.0), (3.0, 4.0), (15.0, 25.0),
        "EUR", identity.day_counter, identity.path_ids, identity,
    )
    netting_rows, basel = rows_from_deflated_profile(
        profile, discount_factors=(1.0, 0.98),
        discount_reference="Yield/EUR/EUR1D", contract_maturity=dates[-1],
        key="NET", netting=True, expected_collateral=(0.0, 0.0),
    )
    trade_rows, _ = rows_from_deflated_profile(
        profile, discount_factors=(1.0, 0.98),
        discount_reference="Yield/EUR/EUR1D", contract_maturity=dates[-1],
        key="TRADE", netting=False,
    )
    values = {field: 0.0 for field in XVA_FIELDS}
    values.update({"CVA": 2.0, "DVA": 1.0,
                   "AllocatedCVA": 2.0, "AllocatedDVA": 1.0,
                   "BaselEPE": basel[0], "BaselEEPE": basel[1]})
    reports = render_exposure_xva_bundle(
        asof=dates[0], maturity=dates[-1], reporting_currency="EUR",
        netting_rows={"NET": netting_rows}, trade_rows={"TRADE": trade_rows},
        xva_rows=(XvaRow(None, "NET", "EUR", "None", values),),
        status_fields=(("Status", "DIAGNOSTIC"),),
        source_sha256=(("sourceFile", "a" * 64),),
    )
    assert set(reports) == {
        "exposure_nettingset_NET.csv", "exposure_trade_TRADE.csv",
        "xva_diagnostic.csv", "run_status.csv",
    }
    assert reports["exposure_nettingset_NET.csv"].splitlines()[1].startswith("NET,2020-01-01")
    assert reports["xva_diagnostic.csv"].splitlines()[1].startswith(",NET,2.00,1.00")
    assert reports["run_status.csv"].splitlines() == [
        "#Field,Value", "Status,DIAGNOSTIC", "#SourceSHA256,", f"sourceFile,{'a' * 64}",
    ]


def test_raw_report_profiles_keep_epe_ene_pfe_and_deflate_only_basel_epe():
    dates = (date(2020, 1, 1), date(2021, 1, 1))
    identity = ScenarioIdentity(
        "raw-report-test", "EUR", "EUR", "LGM", dates[0],
        "Actual/Actual (ISDA)", (0, 1),
    )
    profile = ExposureProfiles(
        dates, (10.0, 40.0), (3.0, 8.0), (15.0, 50.0),
        "EUR", identity.day_counter, identity.path_ids, identity,
    )
    rows, basel = rows_from_raw_profile(
        profile, discount_factors=(1.0, 0.8),
        discount_reference="Yield/EUR/EUR1D", contract_maturity=dates[-1],
        key="NET", netting=True, expected_collateral=(0.0, 0.0),
    )
    assert rows[1].values["EPE"] == 40.0
    assert rows[1].values["ENE"] == 8.0
    assert rows[1].values["PFE"] == 50.0
    assert rows[1].values["BaselEE"] == 50.0
    assert basel[0] == rows[1].values["TimeWeightedBaselEPE"]
    with pytest.raises(TypeError, match="ExposureProfiles"):
        rows_from_raw_profile(
            DeflatedExposureProfiles(
                dates, (10.0, 40.0), (3.0, 8.0), (15.0, 50.0),
                "EUR", identity.day_counter, identity.path_ids, identity,
            ),
            discount_factors=(1.0, 0.8),
            discount_reference="Yield/EUR/EUR1D", contract_maturity=dates[-1],
            key="NET", netting=True, expected_collateral=(0.0, 0.0),
        )
