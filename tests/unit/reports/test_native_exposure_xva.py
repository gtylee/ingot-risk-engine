"""Native inactive-CSA wire output is independent of instrument/currency type."""
import csv
from dataclasses import replace
from datetime import date
from io import StringIO
from importlib import import_module

import numpy as np
import pytest

from ingot.exposure.kernels import (
    CreditInputs, DiscountedMarkCube, NettingAssignments, aggregate_exposures, compute_cva_dva,
)
from ingot.exposure.ore_credit import calculate_ore_static_credit_book
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)
from ingot.scenario_identity import ScenarioIdentity


def _inputs(*, allocation_method="None"):
    dates = (date(2025, 1, 1), date(2025, 7, 1), date(2026, 1, 1))
    identity = ScenarioIdentity("native-profile", "GBP", "GBP", "LGM",
                                dates[0], "ACT/365F", (0, 1))
    # Nonalphabetic storage order ensures the native report groups/sorts IDs.
    ids = ("Z", "A", "B")
    cube = DiscountedMarkCube(
        ids, dates, (
            ((100., 120., 10.), (100., -40., -10.)),
            ((10., 100., 0.), (10., -10., 0.)),
            ((-30., 20., 5.), (-30., -30., -5.)),
        ), "GBP", identity.day_counter, identity.path_ids, identity,
    )
    assignments = NettingAssignments(ids, ("N2", "N1", "N2"))
    credit_a = CreditInputs(dates, (1., .98, .95), (1., .99, .97), .4, .5,
                            identity.day_counter, "credit alpha")
    credit_b = CreditInputs(dates, (1., .97, .93), (1., .99, .96), .4, .5,
                            identity.day_counter, "credit beta")
    return NativeInactiveCsaXvaReportInputs(
        discounted_cube=cube, assignments=assignments,
        credit_book=calculate_ore_static_credit_book(
            cube, assignments, aggregate_exposures(cube, assignments),
            aggregate_exposures(cube, NettingAssignments(ids, ids)),
            {"N1": credit_a, "N2": credit_b}, allocation_method=allocation_method,
            marginal_limit=10.0),
        netting_maturities={"N1": dates[1], "N2": dates[2]},
        trade_maturities={"Z": dates[2], "A": dates[1], "B": dates[2]},
        discount_factors=(1.0, 0.99, 0.98),
        discount_reference="source GBP discount",
        allocation_method=allocation_method,
    )


def _rows(text):
    return list(csv.DictReader(StringIO(text)))


def test_native_xva_groups_multiple_sets_and_respects_independent_maturities():
    reports = render_native_inactive_csa_xva_reports(_inputs())
    rows = _rows(reports["xva.csv"])
    assert [(r["#TradeId"], r["NettingSetId"]) for r in rows] == [
        ("", "N1"), ("A", "N1"), ("", "N2"), ("B", "N2"), ("Z", "N2")]
    assert all(r["DVA"] == "0.00" for r in rows)
    assert all(r["FBA"] == "0.00" for r in rows)
    assert rows[0]["AllocatedCVA"] == rows[0]["CVA"]
    assert rows[1]["AllocatedCVA"] == "0.00"
    a, z = (_rows(reports[f"exposure_trade_{key}.csv"]) for key in ("A", "Z"))
    assert float(a[-1]["TimeWeightedBaselEPE"]) == 0.0  # earlier contract maturity
    assert float(a[1]["TimeWeightedBaselEPE"]) == pytest.approx(50/0.99, abs=.005)
    # Both trade and netting-level xva.csv rows retain the actual maturity
    # average, not the zero exposure report row after the contract matured.
    assert float(rows[0]["BaselEPE"]) == float(rows[1]["BaselEPE"]) == float(a[1]["TimeWeightedBaselEPE"])
    assert float(rows[0]["BaselEEPE"]) == float(rows[1]["BaselEEPE"]) == float(a[1]["TimeWeightedBaselEEPE"])
    assert float(z[-1]["TimeWeightedBaselEPE"]) > 0.0
    assert all(row["AllocatedEPE"] == "0" for row in z)
    n2 = _rows(reports["exposure_nettingset_N2.csv"])
    assert [float(row["ExpectedCollateral"]) for row in n2] == [70., 0., 0.]


def test_native_report_reads_t0_only_for_nets_without_supplied_collateral(monkeypatch):
    inputs = _inputs()
    default = render_native_inactive_csa_xva_reports(inputs)
    inputs = replace(inputs, expected_collateral_by_netting_set={"N1": (7., 6., 5.)})
    values = inputs.discounted_cube.values
    storage_type = type(values)
    original = storage_type.__getitem__
    reads = []

    def observe(storage, index):
        if storage is values:
            reads.append(index)
        return original(storage, index)

    monkeypatch.setattr(storage_type, "__getitem__", observe)
    reports = render_native_inactive_csa_xva_reports(inputs)

    # Both N2 positions, once in storage order. No scan during N1 or any
    # individual trade XVA/exposure rendering, even though those remain live.
    assert reads == [0, 2]
    n1 = _rows(reports["exposure_nettingset_N1.csv"])
    assert [float(row["ExpectedCollateral"]) for row in n1] == [7., 6., 5.]
    assert all(reports[name] == default[name] for name in default
               if name != "exposure_nettingset_N1.csv")
    assert all(float(row["CVA"]) > 0. for row in _rows(reports["xva.csv"]) if row["#TradeId"])


def test_active_computed_funding_is_not_silently_zeroed():
    inputs = _inputs()
    active = ("CVA", "DVA", "FBA", "FCAexOwnSP")
    nets = {key: {"FBA": 4.5, "FCAexOwnSP": 7.25}
            for key in inputs.credit_book.netting}
    trades = {key: {"FBA": 1.25, "FCAexOwnSP": 2.5}
              for key in inputs.credit_book.trades}
    inputs = replace(inputs, active_adjustments=active,
                     computed_adjustments_by_netting_set=nets,
                     computed_adjustments_by_trade=trades)
    rows = _rows(render_native_inactive_csa_xva_reports(inputs)["xva.csv"])
    assert rows[0]["FBA"] == "4.50"
    assert rows[1]["FBA"] == "1.25"
    assert rows[1]["FCAexOwnSP"] == "2.50"
    assert float(rows[0]["DVA"]) > 0.0
    with pytest.raises(ValueError, match="missing or invalid computed"):
        replace(inputs, computed_adjustments_by_trade={})
    with pytest.raises(ValueError, match="missing or invalid computed"):
        replace(inputs, active_adjustments=("CVA",))


def test_native_marginal_allocation_publishes_signed_trade_exposure_and_xva():
    inputs = _inputs(allocation_method="Marginal")
    reports = render_native_inactive_csa_xva_reports(inputs)
    rows = _rows(reports["xva.csv"])
    assert all(row["AllocationMethod"] == "Marginal" for row in rows)
    assert rows[0]["AllocatedCVA"] == rows[0]["CVA"]
    trade = _rows(reports["exposure_trade_A.csv"])
    assert trade[0]["AllocatedEPE"] == trade[0]["AllocatedENE"] == "0"
    assert any(float(row["AllocatedEPE"]) != 0.0 or float(row["AllocatedENE"]) != 0.0
               for row in trade[1:])
    assert any(float(row["AllocatedCVA"]) != 0.0 for row in rows if row["#TradeId"])


def test_native_report_rejects_incompatible_credit_or_maturities():
    inputs = _inputs()
    with pytest.raises(ValueError, match="credit inputs"):
        _reprice_credit(inputs, inputs.discounted_cube, credits={})
    with pytest.raises(ValueError, match="trade identities"):
        replace(inputs, trade_maturities={})
    with pytest.raises(ValueError, match="unsupported or duplicated"):
        replace(inputs, active_adjustments=("CVA", "XVA"))


def _reprice_credit(inputs, cube, *, credits=None, **options):
    assignments = inputs.assignments
    return calculate_ore_static_credit_book(
        cube, assignments, aggregate_exposures(cube, assignments),
        aggregate_exposures(cube, NettingAssignments(cube.trade_ids, cube.trade_ids)),
        ({key: value.credit for key, value in inputs.credit_book.netting.items()}
         if credits is None else credits), **options)


def test_double_exposure_and_credit_publication_preserve_unrounded_profiles():
    original = _inputs()
    old = original.discounted_cube
    values = old.values.array.copy()
    # One path chosen so mean EPE and PFE are different non-binary32
    # endpoints; reporting CVA cents diverge under an accidental recast.
    values[1, 0, 1] = 10_000_000.52
    cube = replace(old, values=values)
    wide = _reprice_credit(original, cube, double_precision=True)
    narrowed = _reprice_credit(original, cube)
    result = render_native_inactive_csa_xva_reports(replace(
        original, discounted_cube=cube, credit_book=wide))
    expected = compute_cva_dva(wide.netting["N1"].profile, wide.netting["N1"].credit)
    assert _rows(result["xva.csv"])[0]["CVA"] == f"{expected.cva:.2f}"
    assert f"{expected.cva:.2f}" != f"{narrowed.netting['N1'].adjustment.cva:.2f}"
    with pytest.raises(ValueError, match="selected cube precision"):
        replace(original, discounted_cube=cube, credit_book=narrowed)
    with pytest.raises(ValueError, match="selected cube precision"):
        _reprice_credit(original, cube, double_precision=True, allocation_method="Marginal")


def test_ore_credit_book_reuses_bound_netting_credit(monkeypatch):
    inputs = _inputs()
    original = inputs.credit_book
    calc = import_module("ingot.exposure.ore_credit")
    integrate = calc.cva_dva_endpoint_values
    calls = []

    def count(epe, ene, credit):
        calls.append((epe, ene, credit))
        return integrate(epe, ene, credit)

    monkeypatch.setattr(calc, "cva_dva_endpoint_values", count)
    net_profiles = {name: result.profile for name, result in original.netting.items()}
    trade_profiles = {name: result.profile for name, result in original.trades.items()}
    credit = {name: result.credit for name, result in original.netting.items()}
    book = calc.calculate_ore_static_credit_book(
        inputs.discounted_cube, inputs.assignments, net_profiles, trade_profiles, credit,
        netting_credit=original.netting)
    assert len(calls) == len(original.trades)
    assert all(book.netting[name] is value for name, value in original.netting.items())
    with pytest.raises(ValueError, match="precalculated native net credit"):
        calc.calculate_ore_static_credit_book(
            inputs.discounted_cube, inputs.assignments, net_profiles, trade_profiles,
            dict(credit, N1=replace(credit["N1"], counterparty_recovery=.5)),
            netting_credit=original.netting)


@pytest.mark.parametrize("dva", [True, False])
def test_static_credit_reads_stored_endpoints_before_report_rounding(dva, monkeypatch):
    baseline = _inputs()
    old = baseline.discounted_cube
    values = old.values.array.copy()
    # Two native float32 trade marks yield a non-float32 mean of the
    # signed net. Both sides cross a CVA/DVA display-cent boundary.
    values[0, :, 1], values[2, :, 1] = (20_000_000., -20_000_000.), (1., -1.)
    np.testing.assert_array_equal(values, values.astype(np.float32))
    cube = replace(old, values=values)
    credits = {key: value.credit for key, value in baseline.credit_book.netting.items()}
    credits["N2"] = replace(credits["N2"], own_survival=(1., .97, .94) if dva else (1., 1., 1.))
    book = _reprice_credit(baseline, cube, credits=credits)
    result = book.netting["N2"]
    assert result.profile.epe[1] == result.profile.ene[1] == 10_000_000.5
    assert result.stored.epe[1] == result.stored.ene[1] == 10_000_000.
    wide = compute_cva_dva(result.profile, credits["N2"])
    assert f"{wide.cva:.2f}" != f"{result.adjustment.cva:.2f}"
    if dva:
        assert f"{wide.dva:.2f}" != f"{result.adjustment.dva:.2f}"
    else:
        assert result.adjustment.dva == 0.0

    # Formatting must not call credit integration after receiving the book.
    def unexpected(*args, **kwargs):
        raise AssertionError("report attempted to recalculate native credit")
    monkeypatch.setattr(import_module("ingot.exposure.ore_credit"), "cva_dva_endpoint_values", unexpected)
    reports = render_native_inactive_csa_xva_reports(replace(
        baseline, discounted_cube=cube, credit_book=book,
        active_adjustments=("CVA", "DVA") if dva else ("CVA",)))
    n2 = _rows(reports["xva.csv"])[2]
    assert n2["CVA"] == n2["AllocatedCVA"] == "180000.18"
    assert n2["DVA"] == n2["AllocatedDVA"] == ("150000.11" if dva else "0.00")
    net = _rows(reports["exposure_nettingset_N2.csv"])[1]
    assert net["EPE"] == net["ENE"] == "10000000.00"
    assert net["PFE"] == "20000001.00"


@pytest.mark.parametrize(("parameters", "expected"), [
    ({}, (True, True)),
    ({"exposureProfiles": "", "exposureProfilesByTrade": "YES"}, (True, True)),
    ({"exposureProfiles": "N", "exposureProfilesByTrade": "YES"}, (False, True)),
    ({"exposureProfiles": "YES", "exposureProfilesByTrade": "N"}, (True, False)),
    ({"exposureProfiles": "N", "exposureProfilesByTrade": "N"}, (False, False)),
])
def test_native_profile_flags_select_files_without_changing_xva(parameters, expected):
    from ingot.reports.ore_request import xva_exposure_profile_flags

    net, trade = xva_exposure_profile_flags(parameters)
    assert (net, trade) == expected
    inputs = _inputs()
    baseline = render_native_inactive_csa_xva_reports(inputs)
    actual = render_native_inactive_csa_xva_reports(
        inputs, netting_profiles=net, trade_profiles=trade)
    assert actual == {
        name: content for name, content in baseline.items()
        if name == "xva.csv"
        or (net and name.startswith("exposure_nettingset_"))
        or (trade and name.startswith("exposure_trade_"))
    }


def test_invalid_native_profile_flag_is_not_treated_as_omitted():
    from ingot.reports.ore_request import OreReportRequestError, xva_exposure_profile_flags

    with pytest.raises(OreReportRequestError, match="XVA/exposureProfilesByTrade"):
        xva_exposure_profile_flags({"exposureProfilesByTrade": "maybe"})


def test_mpor_raw_reports_preserve_both_flow_depths_and_native_axis_order():
    import numpy as np
    from ingot.reports.ore_cube import stream_ore_cube_reports
    from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import gap_cashflows_from_signed_depths

    inputs = _inputs()
    cube = inputs.discounted_cube
    flows = np.zeros((3, 2, 2, 2))
    flows[0, 0, 0] = (10., -4.)
    flows[1, 0, 0] = (2., -11.)
    flows[2, 1, 0] = (3., 0.)
    flows.setflags(write=False)
    raw, net = stream_ore_cube_reports(
        cube, inputs.assignments, native_ties=True, canonical_display_zero=True,
        future_cashflow_depths=flows,
    )
    rows = _rows(b"".join(raw.iter_bytes()).decode())
    assert len(rows) == 3 + 3 * 2 * 2 * 3
    assert [(r["Depth"], r["Value"]) for r in rows[3:6]] == [
        ("0", "120.0000"), ("1", "10.0000"), ("2", "-4.0000")]
    net_rows = _rows(b"".join(net.iter_bytes()).decode())
    assert all(row["Depth"] == "0" for row in net_rows)
    assert gap_cashflows_from_signed_depths(flows, "BothPay") is None
    assert gap_cashflows_from_signed_depths(flows, "WePay").tolist() == [[12., 3.], [0., 0.]]
    assert gap_cashflows_from_signed_depths(flows, "TheyPay").tolist() == [[-15., 0.], [0., 0.]]
    assert gap_cashflows_from_signed_depths(flows, "NonePay").tolist() == [[-3., 3.], [0., 0.]]
    with pytest.raises(ValueError, match="require a saved positive"):
        gap_cashflows_from_signed_depths(None, "NonePay")
