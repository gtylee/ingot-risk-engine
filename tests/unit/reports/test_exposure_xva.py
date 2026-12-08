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


@pytest.mark.parametrize("profile_type,build", [(ExposureProfiles, rows_from_raw_profile),
                                                  (DeflatedExposureProfiles, rows_from_deflated_profile)])
@pytest.mark.parametrize("netting", [False, True])
def test_short_maturity_basel_summary_does_not_use_zero_post_maturity_row(profile_type, build, netting):
    # The last pre-maturity observation is July 1 (maturity is off-grid July 15).
    # ORE's Basel summaries retain April and July averages, while later report
    # observations are still present with zero time-weighted values.
    dates = (date(2025, 1, 1), date(2025, 4, 1), date(2025, 7, 1),
             date(2025, 10, 1), date(2026, 1, 1))
    identity = ScenarioIdentity("short-basel", "USD", "USD", "LGM", dates[0], "ACT/360", (0, 1))
    profile = profile_type(dates, (100., 100., 60., 0., 0.), (0.,)*5, (100., 100., 60., 0., 0.),
                           "USD", identity.day_counter, identity.path_ids, identity)
    rows, summary = build(profile, discount_factors=(1.,)*5, discount_reference="source discount",
                          contract_maturity=date(2025, 7, 15), key="book", netting=netting,
                          expected_collateral=(0.,)*5 if netting else None)
    assert rows[1].time == pytest.approx(90/365)
    assert rows[2].time == pytest.approx(181/365)
    assert rows[2].values["TimeWeightedBaselEPE"] == pytest.approx((100*90+60*91)/181)
    assert summary == pytest.approx((79.88950276243094, 100.))
    assert rows[3].values["TimeWeightedBaselEPE"] == rows[4].values["TimeWeightedBaselEEPE"] == 0.


@pytest.mark.parametrize("clock", ["ACT/360", "ACT/365F", "ACT/ACT(ISDA)"])
def test_report_clock_is_fixed_isda_across_leap_year_and_summary_cutoff(clock):
    # Crossing from 2019 into a leap year distinguishes ISDA weights from the
    # process clock even after normalization. 2021-01-04 is the native
    # WeekendOnly-adjusted 1Y+4D cutoff, and 2021-01-05 is outside it.
    dates = (date(2019, 12, 31), date(2020, 2, 29), date(2020, 7, 1),
             date(2021, 1, 4), date(2021, 1, 5))
    identity = ScenarioIdentity("leap-basel", "GBP", "GBP", "LGM", dates[0], clock, (7,))
    profile = DeflatedExposureProfiles(dates, (25., 40., 15., 10., 5.), (0.,)*5,
                                      (25., 40., 15., 10., 5.), "GBP", clock, (7,), identity)
    rows, summary = rows_from_deflated_profile(
        profile, discount_factors=(1.,)*5, discount_reference="source discount",
        contract_maturity=dates[-1], key="trade", netting=False)
    a, b, c = 1/365 + 59/366, 1/365 + 182/366, 1 + 4/365
    assert [row.time for row in rows] == pytest.approx((0., a, b, c, 1 + 5/365))
    expected = (40*a + 15*(b-a) + 10*(c-b))/c
    assert summary == pytest.approx((expected, 40.))
    assert rows[-1].values["TimeWeightedBaselEPE"] != pytest.approx(expected)


def test_basel_summary_is_zero_if_maturity_precedes_first_future_observation():
    dates = (date(2024, 1, 1), date(2024, 4, 1))
    identity = ScenarioIdentity("no-eligible", "CHF", "CHF", "LGM", dates[0], "ACT/360", (0,))
    profile = ExposureProfiles(dates, (100., 0.), (0., 0.), (100., 0.),
                               "CHF", identity.day_counter, identity.path_ids, identity)
    rows, summary = rows_from_raw_profile(profile, discount_factors=(1., 1.),
        discount_reference="source discount", contract_maturity=date(2024, 2, 1),
        key="trade", netting=False)
    assert rows[0].values["TimeWeightedBaselEPE"] == 100.
    assert rows[1].values["TimeWeightedBaselEPE"] == 0.
    assert summary == (0., 0.)
