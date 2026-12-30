from datetime import date, timedelta
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.exposure_ccs_saved_policy import resolve_saved_ccs_replay_policy
from ingot.collateral.gap_types import MporCashFlowMode
from ingot.errors import UnsupportedInputError


def _case(*, mode="ActualDate", lag=None, agreement=True, overrides=None):
    root = ET.fromstring(
        '<Simulation><Parameters><Grid>3,1M</Grid><Samples>4</Samples><Seed>42</Seed>'
        '<Calendar>TARGET</Calendar><Sequence>SobolBrownianBridge</Sequence></Parameters>'
        '<CrossAssetModel><DomesticCcy>EUR</DomesticCcy></CrossAssetModel></Simulation>'
    )
    node = root.find("Parameters")
    ET.SubElement(node, "MporMode").text = mode
    if lag:
        ET.SubElement(node, "CloseOutLag").text = lag
    terms = dict(
        currency="EUR", call_frequency="1D", post_frequency="1D", margin_period_days=14,
        independent_amount_held=0, remuneration_spread_pay=0, remuneration_spread_receive=0,
        threshold_pay=0, threshold_receive=0, minimum_transfer_amount_pay=0,
        minimum_transfer_amount_receive=0,
    )
    terms.update(overrides or {})
    contract = SimpleNamespace(
        active_terms={"net": SimpleNamespace(**terms)} if agreement else {},
        counterparty_by_netting_set={"net": "counterparty"},
    )
    return root, contract


@pytest.mark.parametrize("calculation", ["Symmetric", "AsymmetricCVA", "AsymmetricDVA", "NoLag"])
def test_default_date_payment_and_transport_layout_are_resolved_together(calculation):
    paired = calculation == "NoLag"
    root, contract = _case(lag="2W" if paired else None)
    policy = resolve_saved_ccs_replay_policy(
        root, {"baseCurrency": "EUR", "calculationType": calculation}, "Y", date(2016, 2, 5), contract)
    assert policy.calculation_type == calculation and policy.paired == paired
    assert policy.payment is MporCashFlowMode.BOTH_PAY and policy.applies_gap_flows
    assert policy.flow_index == (2 if paired else 1)
    assert policy.depth == (4 if paired else 3)
    assert policy.simulation.samples == 4 and policy.calendar_name == "TARGET"


def test_sticky_date_uses_paired_layout_and_defaults_to_no_flow_adjustment():
    root, contract = _case(mode="StickyDate", lag="2W")
    params = {"baseCurrency": "EUR", "calculationType": "NoLag"}
    policy = resolve_saved_ccs_replay_policy(root, params, "N", date(2016, 2, 5), contract)
    assert policy.payment is MporCashFlowMode.NONE_PAY and not policy.applies_gap_flows
    assert policy.depth == 2
    for flow, extras in (("Y", {}), ("N", {"mporCashFlowMode": "BothPay"}),
                         ("N", {"calculationType": "Symmetric"}), ("N", {"MporMode": "ActualDate"})):
        with pytest.raises(UnsupportedInputError, match="flow storage or payment mode"):
            resolve_saved_ccs_replay_policy(root, params | extras, flow, date(2016, 2, 5), contract)


def test_inactive_replay_keeps_default_layout_without_a_calculation_type():
    root, contract = _case(agreement=False)
    params = {"baseCurrency": "EUR"}
    policy = resolve_saved_ccs_replay_policy(root, params, "N", date(2016, 2, 5), contract)
    assert policy.calculation_type is None and policy.depth == 1
    with pytest.raises(UnsupportedInputError, match="require an active agreement"):
        resolve_saved_ccs_replay_policy(root, params | {"calculationType": "Symmetric"},
                                        "N", date(2016, 2, 5), contract)


def test_regular_and_paired_actual_date_allow_directional_eur_terms():
    terms = {"threshold_pay": 100_000, "threshold_receive": 250_000,
             "minimum_transfer_amount_pay": 15_000, "minimum_transfer_amount_receive": 30_000}
    root, contract = _case(overrides=terms)
    params = {"baseCurrency": "EUR", "calculationType": "AsymmetricCVA", "mporCashFlowMode": "WePay"}
    policy = resolve_saved_ccs_replay_policy(root, params, "Y", date(2016, 2, 5), contract)
    assert policy.payment is MporCashFlowMode.WE_PAY and not policy.paired
    root, contract = _case(lag="2W", overrides=terms)
    paired = resolve_saved_ccs_replay_policy(
        root, params | {"calculationType": "NoLag", "mporCashFlowMode": "BothPay"},
        "Y", date(2016, 2, 5), contract)
    assert paired.paired and paired.depth == 4 and paired.applies_gap_flows
    assert paired.payment is MporCashFlowMode.BOTH_PAY


@pytest.mark.parametrize("terms", [
    {"threshold_pay": 100_000}, {"threshold_receive": 250_000},
    {"minimum_transfer_amount_pay": 15_000}, {"minimum_transfer_amount_receive": 30_000},
    {"currency": "USD"},
])
def test_paired_sticky_date_retains_same_currency_zero_term_guard(terms):
    root, contract = _case(mode="StickyDate", lag="2W", overrides=terms)
    with pytest.raises(UnsupportedInputError, match="requires ActualDate"):
        resolve_saved_ccs_replay_policy(
            root, {"baseCurrency": "EUR", "calculationType": "NoLag"},
            "N", date(2016, 2, 5), contract)


def test_paired_actual_date_allows_usd_cash_but_rejects_unverified_currency():
    params = {"baseCurrency": "EUR", "calculationType": "NoLag"}
    root, contract = _case(lag="2W", overrides={
        "currency": "USD", "minimum_transfer_amount_pay": 250_000,
        "minimum_transfer_amount_receive": 250_000})
    policy = resolve_saved_ccs_replay_policy(root, params, "N", date(2016, 2, 5), contract)
    assert policy.paired and policy.currency == "EUR" and policy.applies_gap_flows
    root, contract = _case(lag="2W", overrides={"currency": "GBP"})
    with pytest.raises(UnsupportedInputError, match="EUR or USD CSA"):
        resolve_saved_ccs_replay_policy(root, params, "N", date(2016, 2, 5), contract)


def test_stored_grid_must_match_typed_source_clock_dates_and_lag():
    root, contract = _case(lag="2W")
    policy = resolve_saved_ccs_replay_policy(
        root, {"baseCurrency": "EUR", "calculationType": "NoLag"}, "N", date(2016, 2, 5), contract)
    source = root.find("Parameters")
    ET.SubElement(source, "DayCounter").text = policy.simulation.day_counter
    dates = policy.simulation.date_grid.future_pillars
    def xml():
        return ET.tostring(root, encoding="unicode")

    policy.validate_cube_grid(xml(), dates)
    with pytest.raises(UnsupportedInputError, match="dates, calendar or clock differ"):
        policy.validate_cube_grid(xml(), (dates[0] + timedelta(days=1), *dates[1:]))
    source.find("DayCounter").text = "Actual/360"
    with pytest.raises(UnsupportedInputError, match="dates, calendar or clock differ"):
        policy.validate_cube_grid(xml(), dates)
    source.find("DayCounter").text = policy.simulation.day_counter
    source.find("CloseOutLag").text = "3W"
    with pytest.raises(UnsupportedInputError, match="paired closeout grid"):
        policy.validate_cube_grid(xml(), dates)


@pytest.mark.parametrize("calculation", ["Symmetric", "NoLag"])
@pytest.mark.parametrize("field,value", [("Ordering", "Factors"), ("DirectionIntegers", "JoeKuoD5")])
def test_stored_sobol_bridge_must_match_effective_source_options(calculation, field, value):
    root, contract = _case(lag="2W" if calculation == "NoLag" else None)
    params = {"baseCurrency": "EUR", "calculationType": calculation}
    asof = date(2016, 2, 5)
    policy = resolve_saved_ccs_replay_policy(root, params, "N", asof, contract)
    source = root.find("Parameters")
    ET.SubElement(source, "DayCounter").text = policy.simulation.day_counter
    stored = ET.fromstring(ET.tostring(root))
    stored_params = stored.find("Parameters")
    ET.SubElement(stored_params, "Ordering").text = "Steps"
    ET.SubElement(stored_params, "DirectionIntegers").text = "JoeKuoD7"
    dates = policy.simulation.date_grid.future_pillars

    # Implicit source defaults and explicit native metadata are equivalent.
    policy.validate_cube_grid(ET.tostring(stored, encoding="unicode"), dates)
    ET.SubElement(source, field).text = value
    policy = resolve_saved_ccs_replay_policy(root, params, "N", asof, contract)
    with pytest.raises(UnsupportedInputError, match=f"Sobol {field} differs"):
        policy.validate_cube_grid(ET.tostring(stored, encoding="unicode"), dates)
    stored_params.find(field).text = value
    policy.validate_cube_grid(ET.tostring(stored, encoding="unicode"), dates)


@pytest.mark.parametrize("sequence", ["MersenneTwister", "MersenneTwisterAntithetic", "Sobol",
                                      "Burley2020SobolBrownianBridge"])
def test_only_effective_sobol_stream_options_are_compared(sequence):
    root, contract = _case()
    source = root.find("Parameters")
    source.find("Sequence").text = sequence
    policy = resolve_saved_ccs_replay_policy(
        root, {"baseCurrency": "EUR", "calculationType": "Symmetric"}, "N", date(2016, 2, 5), contract)
    ET.SubElement(source, "DayCounter").text = policy.simulation.day_counter
    dates = policy.simulation.date_grid.future_pillars
    direction = ET.SubElement(source, "DirectionIntegers")
    direction.text = "JoeKuoD5"
    if sequence in {"Sobol", "Burley2020SobolBrownianBridge"}:
        with pytest.raises(UnsupportedInputError, match="Sobol DirectionIntegers differs"):
            policy.validate_cube_grid(ET.tostring(root, encoding="unicode"), dates)
        direction.text = "JoeKuoD7"
    ET.SubElement(source, "Ordering").text = "Factors"
    if sequence == "Burley2020SobolBrownianBridge":
        with pytest.raises(UnsupportedInputError, match="Sobol Ordering differs"):
            policy.validate_cube_grid(ET.tostring(root, encoding="unicode"), dates)
    else:
        policy.validate_cube_grid(ET.tostring(root, encoding="unicode"), dates)


@pytest.mark.parametrize("extra", [
    {"independent_amount_held": 100_000},
    {"independent_amount_held": -100_000},
    {"remuneration_spread_pay": .03},
    {"remuneration_spread_receive": .08},
])
def test_paired_actual_date_allows_ia_and_spreads_only_same_eur(extra):
    params = {"baseCurrency": "EUR", "calculationType": "NoLag"}
    root, contract = _case(lag="2W", overrides=extra)
    assert resolve_saved_ccs_replay_policy(
        root, params, "Y", date(2016, 2, 5), contract).paired
    for mode, lag, override, calc in (
        ("StickyDate", "2W", {}, "NoLag"),
        ("ActualDate", "2W", {"currency": "USD"}, "NoLag"),
        ("ActualDate", None, {}, "Symmetric"),
    ):
        root, contract = _case(mode=mode, lag=lag, overrides=extra | override)
        with pytest.raises(UnsupportedInputError, match="nonzero fixed independent amount"):
            resolve_saved_ccs_replay_policy(
                root, params | {"calculationType": calc}, "N", date(2016, 2, 5), contract)


@pytest.mark.parametrize("lag,days,call,post", [("1W", 7, "1W", "1W"), ("3W", 21, "1W", "2W")])
def test_variable_paired_timing_binds_matching_weekly_grid(lag, days, call, post):
    root, contract = _case(lag=lag, overrides={
        "margin_period_days": days, "call_frequency": call, "post_frequency": post})
    params = {"baseCurrency": "EUR", "calculationType": "NoLag"}
    policy = resolve_saved_ccs_replay_policy(root, params, "Y", date(2016, 2, 5), contract)
    assert policy.closeout_lag == lag
    assert policy.simulation.date_grid.close_out_grid.lag.amount == days // 7
    ET.SubElement(root.find("Parameters"), "DayCounter").text = policy.simulation.day_counter
    dates = policy.simulation.date_grid.future_pillars
    policy.validate_cube_grid(ET.tostring(root, encoding="unicode"), dates)
    root.find("Parameters/CloseOutLag").text = "2W"
    with pytest.raises(UnsupportedInputError, match="bound paired closeout grid"):
        policy.validate_cube_grid(ET.tostring(root, encoding="unicode"), dates)
    with pytest.raises(UnsupportedInputError, match="matching CSA MPOR"):
        resolve_saved_ccs_replay_policy(root, params, "Y", date(2016, 2, 5), contract)


@pytest.mark.parametrize("controls", [
    {"post_frequency": "3D"},
    {"post_frequency": "2W"},
    {"currency": "USD"},
    {"minimum_transfer_amount_pay": 1000},
])
def test_extended_timing_refuses_unverified_or_beyond_mpor_terms(controls):
    root, contract = _case(lag="1W", overrides={
        "margin_period_days": 7, "call_frequency": "1W", "post_frequency": "1W", **controls})
    with pytest.raises(UnsupportedInputError, match="active CSA timing"):
        resolve_saved_ccs_replay_policy(root, {"baseCurrency":"EUR", "calculationType": "NoLag"},
                                        "Y", date(2016, 2, 5), contract)


def test_multiple_legal_sets_are_scoped_per_agreement():
    root, contract = _case(lag="2W")
    contract.counterparty_by_netting_set["other"] = "same-counterparty"
    other = SimpleNamespace(**vars(contract.active_terms["net"]))
    other.minimum_transfer_amount_pay = 30000
    contract.active_terms["other"] = other
    params = {"baseCurrency": "EUR", "calculationType": "NoLag"}
    assert resolve_saved_ccs_replay_policy(root, params, "N", date(2016, 2, 5), contract).paired
    other.currency = "GBP"
    with pytest.raises(UnsupportedInputError, match="requires ActualDate"):
        resolve_saved_ccs_replay_policy(root, params, "N", date(2016, 2, 5), contract)


def test_mixed_active_inactive_signed_scope_is_explicit():
    root, contract = _case(lag="2W")
    contract.counterparty_by_netting_set["unsecured"] = "other-counterparty"
    assert resolve_saved_ccs_replay_policy(
        root, {"baseCurrency": "EUR", "calculationType": "NoLag", "mporCashFlowMode": "WePay"},
        "Y", date(2016, 2, 5), contract).paired
    with pytest.raises(UnsupportedInputError, match="require paired NoLag"):
        resolve_saved_ccs_replay_policy(
            root, {"baseCurrency": "EUR", "calculationType": "Symmetric"},
            "N", date(2016, 2, 5), contract)


@pytest.mark.parametrize("mode,expected", [
    ("NonePay", (12.0, -12.0)),
    ("WePay", (20.0, 0.0)),
    ("TheyPay", (-8.0, -12.0)),
])
def test_gap_payment_resolves_each_net_even_when_portfolio_flows_cancel(mode, expected):
    import numpy as np
    from ingot.exposure.kernels import NettingAssignments
    from ingot.adapters.report_inputs.exposure_ccs_mpor_reports import _netting_gap_cashflows

    root, contract = _case(lag="2W")
    contract.counterparty_by_netting_set["other"] = "other-counterparty"
    contract.active_terms["other"] = SimpleNamespace(**vars(contract.active_terms["net"]))
    policy = resolve_saved_ccs_replay_policy(
        root, {"baseCurrency": "EUR", "calculationType": "NoLag", "mporCashFlowMode": mode},
        "Y", date(2016, 2, 5), contract)
    assignments = NettingAssignments(("A", "B", "C"), ("net", "other", "net"))
    signed = np.array([[[[20., 0.]]], [[[0., -12.]]], [[[0., -8.]]]])
    assert [_netting_gap_cashflows(signed, assignments, key, policy)[0, 0]
            for key in ("net", "other")] == list(expected)


def test_inactive_net_uses_default_exposure_plus_own_signed_gap():
    import numpy as np
    from ingot.adapters.report_inputs.exposure_ccs_mpor_reports import _inactive_gap_marks
    from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments, aggregate_exposures
    from ingot.scenario_identity import ScenarioIdentity

    days = (date(2016, 2, 5), date(2016, 3, 7))
    paths = (0, 1)
    identity = ScenarioIdentity("mixed", "EUR", "EUR", "LGM", days[0], "ACT/365F", paths)
    cube = DiscountedMarkCube(
        ("A", "B", "C"), days,
        np.array([[[10., 100_000_000.], [10., -20.]],
                  [[5., 30.], [5., 40.]], [[100., 1000.], [100., 2000.]]], dtype=np.float32),
        "EUR", "ACT/365F", paths, identity)
    marks = _inactive_gap_marks(cube, NettingAssignments(cube.trade_ids, ("net", "net", "other")),
                               "net", np.array([[1.25, -30.]]))
    np.testing.assert_array_equal(marks.values.array[0], [[15., 100_000_031.25], [15., -10.]])
    profile = aggregate_exposures(marks, NettingAssignments(("net",), ("net",)))["net"]
    assert profile.epe == (15., 50_000_015.625)
    assert profile.ene == (0., 5.)
    import csv
    from io import StringIO
    from ingot.reports.ore_cube import stream_ore_net_cube_with_collateral

    report = stream_ore_net_cube_with_collateral(
        cube, NettingAssignments(cube.trade_ids, ("net", "net", "other")),
        {"other": SimpleNamespace(stored_exposure=np.array([[7., 8.]]))},
        inactive_future={"net": marks.values.array[0, :, 1:].T}, closeout_depth=True)
    rows = list(csv.DictReader(StringIO(b"".join(report.iter_bytes()).decode())))
    assert [(r["#Id"], r["Depth"], float(r["Value"])) for r in rows] == [
        ("net", "0", 15.), ("other", "0", 100.),
        ("net", "0", 100_000_032.), ("net", "0", -10.),
        ("other", "1", 7.), ("other", "1", 8.),
    ]


@pytest.mark.parametrize("overrides,lag", [
    ({"independent_amount_held": 100_000}, "2W"),
    ({"margin_period_days": 7, "call_frequency": "1W", "post_frequency": "1W"}, "1W"),
])
def test_crossed_new_multi_net_controls_remain_explicitly_unverified(overrides, lag):
    root, contract = _case(lag=lag, overrides=overrides)
    contract.counterparty_by_netting_set["other"] = "other-counterparty"
    contract.active_terms["other"] = SimpleNamespace(**vars(contract.active_terms["net"]))
    with pytest.raises(UnsupportedInputError, match="requires one non-option netting set"):
        resolve_saved_ccs_replay_policy(
            root, {"baseCurrency": "EUR", "calculationType": "NoLag"},
            "Y", date(2016, 2, 5), contract)


@pytest.mark.parametrize("calculation", ["Symmetric", "AsymmetricCVA", "AsymmetricDVA"])
def test_stored_default_modes_retain_daily_two_week_timing(calculation):
    params = {"baseCurrency": "EUR", "calculationType": calculation}
    root, contract = _case()
    standard = resolve_saved_ccs_replay_policy(root, params, "Y", date(2016, 2, 5), contract)
    assert not standard.paired and standard.closeout_lag is None
    for controls in (
        {"margin_period_days": 7, "call_frequency": "1W", "post_frequency": "1W"},
        {"margin_period_days": 21},
        {"call_frequency": "1W", "post_frequency": "2W"},
    ):
        root, contract = _case(overrides=controls)
        with pytest.raises(UnsupportedInputError, match="extended active CSA timing requires paired ActualDate NoLag"):
            resolve_saved_ccs_replay_policy(root, params, "Y", date(2016, 2, 5), contract)
