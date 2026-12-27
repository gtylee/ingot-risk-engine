"""Native inactive-CSA wire output is independent of instrument/currency type."""
import csv
from dataclasses import replace
from datetime import date
from io import StringIO

import pytest

from ingot.exposure.kernels import (
    CreditInputs, DiscountedMarkCube, NettingAssignments, aggregate_exposures,
)
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)
from ingot.scenario_identity import ScenarioIdentity


def _inputs():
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
        profiles_by_netting_set=aggregate_exposures(cube, assignments),
        profiles_by_trade=aggregate_exposures(cube, NettingAssignments(ids, ids)),
        netting_maturities={"N1": dates[1], "N2": dates[2]},
        trade_maturities={"Z": dates[2], "A": dates[1], "B": dates[2]},
        discount_factors=(1.0, 0.99, 0.98),
        discount_reference="source GBP discount",
        credit_by_netting_set={"N1": credit_a, "N2": credit_b},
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
            for key in inputs.profiles_by_netting_set}
    trades = {key: {"FBA": 1.25, "FCAexOwnSP": 2.5}
              for key in inputs.profiles_by_trade}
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
    inputs = replace(_inputs(), allocation_method="Marginal", marginal_allocation_limit=10.0)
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
        replace(inputs, credit_by_netting_set={})
    with pytest.raises(ValueError, match="trade identities"):
        replace(inputs, trade_maturities={})
    with pytest.raises(ValueError, match="unsupported or duplicated"):
        replace(inputs, active_adjustments=("CVA", "XVA"))


def test_double_exposure_and_credit_publication_preserve_unrounded_profiles():
    original = _inputs()
    old = original.discounted_cube
    from ingot.exposure.kernels import compute_cva_dva
    from ingot.reports.exposure import native_float_exposure_profile

    values = old.values.array.copy()
    # One path chosen so mean EPE and PFE are different non-binary32
    # endpoints; reporting CVA cents diverge under an accidental recast.
    values[1, 0, 1] = 10_000_000.52
    cube = replace(old, values=values)
    net_profiles = aggregate_exposures(cube, original.assignments)
    trade_profiles = aggregate_exposures(cube, NettingAssignments(cube.trade_ids, cube.trade_ids))
    result = render_native_inactive_csa_xva_reports(replace(
        original, discounted_cube=cube, profiles_by_netting_set=net_profiles,
        profiles_by_trade=trade_profiles, double_precision=True))
    expected = compute_cva_dva(net_profiles["N1"], original.credit_by_netting_set["N1"])
    narrowed = compute_cva_dva(
        native_float_exposure_profile(net_profiles["N1"]), original.credit_by_netting_set["N1"])
    assert _rows(result["xva.csv"])[0]["CVA"] == f"{expected.cva:.2f}"
    assert f"{expected.cva:.2f}" != f"{narrowed.cva:.2f}"
    with pytest.raises(ValueError, match="selected cube precision"):
        replace(original, discounted_cube=cube)
    with pytest.raises(ValueError, match="selected cube precision"):
        replace(original, double_precision=True, allocation_method="Marginal")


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
