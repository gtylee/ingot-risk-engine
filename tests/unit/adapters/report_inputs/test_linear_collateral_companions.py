from datetime import date
from types import SimpleNamespace

from ingot.adapters.report_inputs.exposure_linear_lgm_reports import render_linear_collateral_companions


def test_linear_collateral_companions_use_computed_intervals_and_respect_cva_request():
    dates = (date(2016, 2, 5), date(2016, 5, 6), date(2016, 8, 5))
    run = SimpleNamespace(
        discounted_cube=SimpleNamespace(dates=dates),
        profiles_by_netting_set={"secured": None, "unsecured": None},
        active_exposure_by_netting_set={
            "secured": SimpleNamespace(expected_collateral=(0., 42., -10.)),
        },
        active_collateral_increments_by_netting_set={"secured": ((2., -1.), (3., 4.))},
    )
    reports = render_linear_collateral_companions(run, cva_sensitivity_active=False)
    assert reports["colva_nettingset_secured.csv"].splitlines()[1:] == [
        "secured,#N/A,#N/A,#N/A,#N/A,1.0000,#N/A,7.0000",
        "secured,2016-05-06,0.2486,42.0000,2.0000,2.0000,3.0000,3.0000",
        "secured,2016-08-05,0.4973,-10.0000,-1.0000,1.0000,4.0000,7.0000",
    ]
    assert reports["colva_nettingset_unsecured.csv"].splitlines()[-1].endswith(",0.0000" * 5)
    assert reports["cva_sensitivity_nettingset_secured.csv"] == (
        "#NettingSet,Time,CvaHazardRateSensitivity,CvaSpreadSensitivity\n"
    )
    assert render_linear_collateral_companions(run, cva_sensitivity_active=True) == {
        name: value for name, value in reports.items() if name.startswith("colva_")
    }
