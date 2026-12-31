from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import QuantLib as ql

from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import (
    build_active_csa_mpor_netting_result,
    run_active_csa_mpor_request,
    ActiveCsaMporSourceRun, render_active_csa_mpor_reports,
)
from ingot.adapters.scenario_inputs.active_csa_mpor_types import ActiveCsaMporRequest
from ingot.collateral.ore_request_types import NettingSetTerms, OpeningVariationMargin
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.exposure.kernels import CreditInputs, DiscountedMarkCube, NettingAssignments
from ingot.scenario_identity import ScenarioIdentity


def test_mixed_trade_cube_is_netted_before_active_csa_and_cva():
    asof = date(2026, 1, 1)
    dates = tuple(asof + timedelta(days=n) for n in (0, 14, 28))
    path_ids = (0, 1, 2)
    identity = ScenarioIdentity("mixed-active-csa", "EUR", "EUR", "LGM", asof,
                                "ACT/365", path_ids)
    # Two different product lanes share a legal agreement; their values must
    # offset before the CSA's threshold/MTA and CVA are applied.
    cube = DiscountedMarkCube(
        ("IRS-EUR", "CCS-EUR-USD"), dates,
        (((2_000_000.0, 2_500_000.0, 2_200_000.0),
           (-1_500_000.0, -1_000_000.0, -1_100_000.0),
           (500_000.0, 700_000.0, 600_000.0)),
         ((-400_000.0, -300_000.0, -200_000.0),
           (3_100_000.0, -400_000.0, -300_000.0),
           (1_100_000.0, -200_000.0, -300_000.0))),
        "EUR", "ACT/365", path_ids, identity,
    )
    assignments = NettingAssignments(cube.trade_ids, ("CPTY_A", "CPTY_A"))
    terms = NettingSetTerms(
        netting_set_id="CPTY_A", currency="EUR", remuneration_index="EUR-ESTER",
        threshold_pay=1_250_000.0, threshold_receive=750_000.0,
        minimum_transfer_amount_pay=100_000.0,
        minimum_transfer_amount_receive=200_000.0,
        independent_amount_held=0.0, independent_amount_type="FIXED",
        call_frequency="1D", post_frequency="1D", margin_period_of_risk="2W",
        margin_period_days=14, remuneration_spread_pay=0.0,
        remuneration_spread_receive=0.0, eligible_collateral_currencies=("EUR",),
    )
    ledger = PathwiseFixingLedger(
        index_name="EUR-ESTER", currency="EUR", index_day_counter="Actual/360",
        projection_curve_reference="Yield/EUR/EUR1D", update_dates=dates,
        fixing_dates=dates, value_dates=dates,
        maturity_dates=tuple(day + timedelta(days=1) for day in dates),
        accruals=(1 / 360,) * len(dates), rates=((0.02,) * len(path_ids),) * len(dates),
        path_ids=path_ids, identity=identity, source_id="a" * 64,
    )
    credit = CreditInputs(dates, (1.0, 0.99, 0.98), (1.0, 1.0, 1.0),
                          0.4, 0.0, "ACT/365", "synthetic-credit-source")

    result = build_active_csa_mpor_netting_result(
        cube, assignments, terms, ledger, credit, maturity=dates[-1], quantile=0.95,
    )
    typed = run_active_csa_mpor_request(ActiveCsaMporRequest(
        cube, assignments, terms, ledger, credit, dates[-1], 0.95,
    ))

    assert result.netting_set_id == "CPTY_A"
    assert result.exposure.profiles.dates == dates
    assert result.exposure.profiles.identity == identity
    assert len(result.exposure.stored_exposure) == len(dates) - 1
    assert result.adjustments.cva >= 0.0
    assert result.adjustments.dva == 0.0
    assert typed.exposure.profiles == result.exposure.profiles
    assert typed.adjustments == result.adjustments
    # Collateral reduces the closeout profile; incoming/outgoing payment signs
    # and pathwise account balances remain explicit in the result.
    assert np.isfinite(np.asarray(result.exposure.settled_collateral)).all()
    assert result.exposure.expected_collateral[1] != 0.0


def test_typed_python_request_refuses_incomplete_resolved_binding():
    import pytest
    with pytest.raises(ValueError, match="resolved cube, assignment"):
        ActiveCsaMporRequest(None, None, None, None, None, date(2026, 1, 1), .95)


def test_typed_python_request_refuses_unverified_mixed_opening_vm_and_im():
    import pytest
    from ingot.errors import UnsupportedInputError

    asof = date(2026, 1, 1)
    dates = (asof, asof + timedelta(days=1))
    paths = (0, 1)
    identity = ScenarioIdentity("typed-mixed-opening", "EUR", "EUR", "LGM", asof,
                                "ACT/365", paths)
    cube = DiscountedMarkCube(("swap",), dates, (((100., 110.), (100., 110.)),),
                              "EUR", "ACT/365", paths, identity)
    assignments = NettingAssignments(("swap",), ("CPTY_A",))
    terms = NettingSetTerms("CPTY_A", "EUR", "EUR-ESTER", 0., 0., 0., 0., 0.,
                            "FIXED", "1D", "1D", "2W", 14, 0., 0., ("EUR",))
    ledger = PathwiseFixingLedger(
        "EUR-ESTER", "EUR", "Actual/360", "EUR-ESTER", dates, dates, dates,
        tuple(day + timedelta(days=1) for day in dates), (1 / 360,) * 2,
        ((0., 0.), (0., 0.)), paths, identity, "f" * 64,
    )
    credit = CreditInputs(dates, (1., .99), (1., 1.), .4, 0., "ACT/365", "credit")
    request = ActiveCsaMporRequest(
        cube, assignments, terms, ledger, credit, dates[-1], .95,
        opening_vm=OpeningVariationMargin("CPTY_A", "EUR", 5.), opening_im=20.,
    )
    with pytest.raises(UnsupportedInputError, match="requires zero opening VM"):
        run_active_csa_mpor_request(request)


def test_active_csa_report_slice_marks_unimplemented_adjustments_unavailable():
    result = _synthetic_result()
    source = ActiveCsaMporSourceRun(
        result, NettingAssignments(("IRS-EUR", "CCS-EUR-USD"), ("CPTY_A", "CPTY_A")),
        "CPTY_A", "BANK", date(2026, 1, 29), (("source", "a" * 64),),
        "b" * 64, "credit-source",
    )
    discount = ql.FlatForward(ql.Date(1, 1, 2026), 0.02, ql.Actual365Fixed())
    assembly = SimpleNamespace(
        roles={"pricing": SimpleNamespace(selector=SimpleNamespace(objects={
            "DiscountingCurves": SimpleNamespace(values={"EUR": "EUR-OIS"}),
        }))},
        available_curves={"EUR-OIS": discount},
    )

    reports = render_active_csa_mpor_reports(source, assembly)

    assert set(reports) == {"exposure_nettingset_CPTY_A.csv", "xva.csv"}
    assert reports["xva.csv"].startswith("#TradeId,NettingSetId,CVA,DVA,")
    assert ",#N/A,#N/A,#N/A," in reports["xva.csv"]
    assert "CPTY_A,2026-01-01,0.000000," in reports["exposure_nettingset_CPTY_A.csv"]


def _synthetic_result():
    asof = date(2026, 1, 1)
    dates = tuple(asof + timedelta(days=n) for n in (0, 14, 28))
    path_ids = (0, 1, 2)
    identity = ScenarioIdentity("mixed-active-csa", "EUR", "EUR", "LGM", asof,
                                "ACT/365", path_ids)
    cube = DiscountedMarkCube(
        ("IRS-EUR", "CCS-EUR-USD"), dates,
        (((2_000_000.0, 2_500_000.0, 2_200_000.0),
          (-1_500_000.0, -1_000_000.0, -1_100_000.0),
          (500_000.0, 700_000.0, 600_000.0)),
         ((-400_000.0, -300_000.0, -200_000.0),
          (3_100_000.0, -400_000.0, -300_000.0),
          (1_100_000.0, -200_000.0, -300_000.0))),
        "EUR", "ACT/365", path_ids, identity,
    )
    assignments = NettingAssignments(cube.trade_ids, ("CPTY_A", "CPTY_A"))
    terms = NettingSetTerms(
        netting_set_id="CPTY_A", currency="EUR", remuneration_index="EUR-ESTER",
        threshold_pay=1_250_000.0, threshold_receive=750_000.0,
        minimum_transfer_amount_pay=100_000.0,
        minimum_transfer_amount_receive=200_000.0,
        independent_amount_held=0.0, independent_amount_type="FIXED",
        call_frequency="1D", post_frequency="1D", margin_period_of_risk="2W",
        margin_period_days=14, remuneration_spread_pay=0.0,
        remuneration_spread_receive=0.0, eligible_collateral_currencies=("EUR",),
    )
    ledger = PathwiseFixingLedger(
        index_name="EUR-ESTER", currency="EUR", index_day_counter="Actual/360",
        projection_curve_reference="Yield/EUR/EUR1D", update_dates=dates,
        fixing_dates=dates, value_dates=dates,
        maturity_dates=tuple(day + timedelta(days=1) for day in dates),
        accruals=(1 / 360,) * len(dates), rates=((0.02,) * len(path_ids),) * len(dates),
        path_ids=path_ids, identity=identity, source_id="a" * 64,
    )
    credit = CreditInputs(dates, (1.0, 0.99, 0.98), (1.0, 1.0, 1.0),
                          0.4, 0.0, "ACT/365", "synthetic-credit-source")
    return build_active_csa_mpor_netting_result(
        cube, assignments, terms, ledger, credit, maturity=dates[-1], quantile=0.95,
    )


def test_common_active_publication_contains_only_scoped_diagnostic_reports():
    from ingot.adapters.report_inputs.exposure_ccs_xva_reports import render_active_ccs_diagnostic_reports

    result = _synthetic_result()
    profile = result.exposure.profiles
    run = SimpleNamespace(
        active_exposure_by_netting_set={"CPTY_A": result.exposure},
        profiles_by_netting_set={"CPTY_A": profile},
        adjustments_by_netting_set={"CPTY_A": result.adjustments},
        netting_maturities={"CPTY_A": profile.dates[-1]},
        base_currency_discount_factors=(1.0,) * len(profile.dates),
        base_currency_discount_reference="EUR-OIS",
        raw_cube=SimpleNamespace(currency="EUR"),
    )
    reports = render_active_ccs_diagnostic_reports(run)
    assert set(reports) == {"exposure_nettingset_CPTY_A_diagnostic.csv", "xva_diagnostic.csv"}
    row = reports["xva_diagnostic.csv"].splitlines()[1]
    assert row.startswith(f",CPTY_A,{result.adjustments.cva:.2f},#N/A,")
    assert all("trade_" not in name for name in reports)


def test_foreign_collateral_fx_paths_are_exactly_bound():
    from dataclasses import replace
    import pytest
    from ingot.collateral.remuneration import CollateralFxPaths

    profile = _synthetic_result().exposure.profiles
    fx = CollateralFxPaths("GBP", profile.dates,
        ((1.25, 1.25, 1.25), (1.2, 1.3, 1.4), (1.1, 1.2, 1.3)), profile.identity)
    assert fx.currency == "GBP"
    with pytest.raises(ValueError):
        replace(fx, rates=((1.25, 1.2, 1.25), *fx.rates[1:]))
    with pytest.raises(ValueError):
        replace(fx, currency="EUR")


def test_foreign_csa_converts_daily_margin_and_settled_balance():
    from ingot.collateral.remuneration import CollateralFxPaths
    from ingot.adapters.scenario_inputs.ore_mpor_symmetric import ore_symmetric_default_exposure
    asof = date(2026, 1, 1)
    dates = tuple(asof + timedelta(days=n) for n in (0, 1, 2))
    identity = ScenarioIdentity("foreign-csa", "EUR", "EUR", "LGM", asof, "ACT/365", (0,))
    cube = DiscountedMarkCube(("T",), dates, (((100., 100., 100.),),),
                                "EUR", "ACT/365", (0,), identity)
    assignments = NettingAssignments(("T",), ("A",))
    terms = NettingSetTerms("A", "GBP", "GBP-SONIA", 0., 0., 0., 0., 0., "FIXED",
                        "1D", "1D", "1D", 1, 0., 0., ("GBP",))
    fx = CollateralFxPaths("GBP", dates, ((2.,), (2.,), (2.,)), identity)
    ledger = PathwiseFixingLedger("GBP-SONIA", "GBP", "Actual/365 (Fixed)", "GBP-OIS",
        dates, dates, dates, tuple(day + timedelta(days=1) for day in dates),
        (1/365,) * 3, ((0.,),) * 3, (0,), identity, "source", fx)
    result = ore_symmetric_default_exposure(cube, assignments, terms, ledger,
                                            maturity=dates[-1], quantile=.95)
    assert result.settled_collateral == ((100.,), (100.,))
    assert result.stored_exposure == ((0.,), (0.,))
    from dataclasses import replace
    import numpy as np
    from ingot.exposure.array_storage import NativeStoredFloat32Array
    native = NativeStoredFloat32Array.from_values(np.asarray(cube.values, dtype=np.float32),
        cube.values.shape, name="native stored marks")
    compact = replace(cube, values=native)
    assert ore_symmetric_default_exposure(compact, assignments, terms, ledger,
        maturity=dates[-1], quantile=.95) == result


def test_mixed_csa_diagnostic_unsecured_initial_collateral_matches_native():
    from ingot.adapters.report_inputs.exposure_ccs_xva_reports import render_active_ccs_diagnostic_reports
    import csv
    result = _synthetic_result()
    profile = result.exposure.profiles
    run = SimpleNamespace(
        active_exposure_by_netting_set={"CPTY_A": result.exposure},
        profiles_by_netting_set={"CPTY_A": profile, "CPTY_B": profile},
        adjustments_by_netting_set={"CPTY_A": result.adjustments, "CPTY_B": result.adjustments},
        netting_maturities={"CPTY_A": profile.dates[-1], "CPTY_B": profile.dates[-1]},
        base_currency_discount_factors=(1.0,) * len(profile.dates),
        base_currency_discount_reference="EUR-OIS",
        raw_cube=SimpleNamespace(currency="EUR"),
    )
    rows = list(csv.DictReader(render_active_ccs_diagnostic_reports(run)[
        "exposure_nettingset_CPTY_B_diagnostic.csv"].splitlines()))
    assert float(rows[0]["ExpectedCollateral"]) == round(profile.epe[0] - profile.ene[0], 2)
    assert all(float(row["ExpectedCollateral"]) == 0 for row in rows[1:])


def test_active_remuneration_rejects_unfiltered_asof_history():
    import pytest
    from ingot.errors import UnsupportedInputError
    from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import _source_remuneration_ledger
    asof = date(2026, 1, 1)
    terms = NettingSetTerms("A", "GBP", "GBP-SONIA", 0., 0., 0., 0., 0., "FIXED",
                           "1D", "1D", "1D", 1, 0., 0., ("GBP",))
    market = SimpleNamespace(projection_curves={"GBP-SONIA": SimpleNamespace(currency="GBP")})
    with pytest.raises(UnsupportedInputError, match="shared pre-asof fixing history"):
        _source_remuneration_ledger(market, terms,
            historical_fixings={("GBP-SONIA", asof): .02}, asof=asof, source_hashes=())


def test_direct_active_source_guard_rejects_mpor_adjustment_and_disabled_individual_reports(tmp_path):
    import pytest
    from ingot.errors import UnsupportedInputError
    from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import _ore_params
    source = tmp_path / "ore.xml"
    for flag, value in (("firstMporCollateralAdjustment", "Y"), ("writeIndividualExposureReports", "N")):
        source.write_text(f'<ORE><Analytics><Analytic type="xva"><Parameter name="active">Y</Parameter>'
                          f'<Parameter name="calculationType">Symmetric</Parameter><Parameter name="cva">Y</Parameter>'
                          f'<Parameter name="{flag}">{value}</Parameter></Analytic></Analytics></ORE>')
        with pytest.raises(UnsupportedInputError, match=flag):
            _ore_params(source)


def test_remuneration_uses_exact_configured_market_index_spelling():
    """Canonical fixing name must not erase the actual selected curve binding."""
    from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import _source_remuneration_ledger
    from types import SimpleNamespace
    from ingot.errors import UnsupportedInputError
    import pytest

    asof = date(2016, 2, 5)
    dates = (asof, date(2016, 5, 6))
    paths = (0, 1)
    identity = ScenarioIdentity("fedfunds-case", "EUR", "EUR", "LGM", asof, "ACT/365F", paths)
    terms = NettingSetTerms("A", "USD", "USD-FedFunds", 0., 0., 0., 0., 0., "FIXED",
                           "1D", "1D", "1W", 7, 0., 0., ("USD",))
    curve = SimpleNamespace(currency="USD", reference="Yield/USD/USD1D")
    queried = []
    def forward_rate(name, day, value_date, maturity_date, accrual):
        queried.append(name)
        return (0.01, 0.01)
    market = SimpleNamespace(
        paths=SimpleNamespace(grid=SimpleNamespace(calendar_dates=dates),
            identity=identity,path_ids=paths,curve_fingerprints={curve.reference:"curve-fp"},
            model_spec_fingerprint="model-fp"),
        projection_curves={"USD-FedFunds":curve},
        forward_rate=forward_rate,
        fx_spot=lambda *args: (0.9, 0.9))
    ledger = _source_remuneration_ledger(market, terms, historical_fixings={},
                                        asof=asof, source_hashes=(("source","digest"),))
    assert queried == ["USD-FedFunds"] * len(dates)
    assert ledger.index_name == "USD-FEDFUNDS"
    assert ledger.projection_curve_reference == curve.reference
    assert ledger.collateral_fx.currency == "USD"
    market.projection_curves["USD-FEDFUNDS"] = curve
    with pytest.raises(UnsupportedInputError, match="ambiguous"):
        _source_remuneration_ledger(market, terms, historical_fixings={},
                                    asof=asof, source_hashes=(("source","digest"),))


def test_active_diagnostic_uses_native_float_epe_ene_but_double_basel():
    """Native FloatNPVCube stores EPE/ENE before the report's cent rounding."""
    import csv
    from dataclasses import replace
    from ingot.reports.active_exposure_xva import render_active_csa_diagnostic_reports

    result = _synthetic_result()
    profile = replace(result.exposure.profiles,
        epe=(388570.515, *result.exposure.profiles.epe[1:]))
    reports = render_active_csa_diagnostic_reports(
        profiles_by_netting_set={"CPTY_A":profile},
        adjustments_by_netting_set={"CPTY_A":result.adjustments},
        netting_maturities={"CPTY_A":profile.dates[-1]},
        expected_collateral_by_active_netting={"CPTY_A":result.exposure.expected_collateral},
        discount_factors=(1.,)*len(profile.dates),discount_reference="EUR-OIS",
        currency=profile.currency)
    row = next(csv.DictReader(reports["exposure_nettingset_CPTY_A_diagnostic.csv"].splitlines()))
    assert row["EPE"] == f"{float(np.float32(profile.epe[0])):.2f}"
    assert row["BaselEE"] == f"{profile.epe[0]:.2f}"
    assert row["EPE"] != row["BaselEE"]


def test_directional_mta_follows_the_required_transfer_and_includes_equality():
    from ingot.collateral.ore_margin_account import _margin

    terms = NettingSetTerms("A", "EUR", "EUR-EONIA", 100_000., 250_000.,
                            15_000., 30_000., 0., "FIXED", "1D", "1D", "2W",
                            14, 0., 0., ("EUR",))
    marks = np.array([295_000., 295_001., -120_000., -120_001., 250_000., -100_000.])
    settled = np.array([60_000., 60_000., -50_000., -50_000., 20_000., -20_000.])
    np.testing.assert_array_equal(_margin(terms, marks, settled, 0.),
                                  [-15_000., 0., 30_000., 0., -20_000., 0.])
    # An outstanding receipt also reduces the call that is tested against MTA.
    assert _margin(terms, -120_000., -50_000., 1.) == 0.


def test_foreign_csa_opening_balance_can_survive_a_below_mta_fx_topup():
    from dataclasses import replace
    from ingot.collateral.ore_margin_account import replay_margin_account

    zero = NettingSetTerms("A", "USD", "USD-FedFunds", 0., 0., 0., 0.,
                           0., "FIXED", "1D", "1D", "2W", 14, 0., 0., ("USD",))
    marks = np.full((2, 1), 160_000.)
    fx = np.full_like(marks, 0.8)
    for terms, future in ((zero, 160_000.),
                          (replace(zero, minimum_transfer_amount_receive=50_000.), 128_000.)):
        result = replay_margin_account(terms, marks, fx, np.zeros_like(marks),
                                       np.array([0, 1]), 1, calculation_type="NoLag")
        assert result[1, 0] == future


def test_immediate_weekly_vm_is_not_settled_after_the_last_margin_event():
    from ingot.collateral.ore_margin_account import replay_margin_account

    terms = NettingSetTerms("A", "EUR", "EUR-EONIA", 0., 0., 0., 0.,
                           0., "FIXED", "1W", "1W", "1W", 7, 0., 0., ("EUR",))
    marks = np.array([[100.], [200.], [0.], [0.]])
    settled = replay_margin_account(
        terms, marks, np.ones_like(marks), np.zeros_like(marks),
        np.array([0, 7, 14, 15]), 14, calculation_type="NoLag")
    # Day 7's call settles retroactively at the next event, on day 14.
    # Day 14's return call never sees another margin update, so the account
    # retains the balance until closeAccount writes zero on day 15.
    np.testing.assert_array_equal(settled[:, 0], [100., 200., 200., 0.])
