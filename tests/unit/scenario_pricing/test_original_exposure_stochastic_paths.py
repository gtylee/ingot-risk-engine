"""Source-bound cap/floor and FX products on supplied domestic paths."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
from ingot.adapters.product_inputs.raw_capfloor_pricing import (
    _source_fixings, price_original_exposure_capfloors,
)
from ingot.adapters.report_inputs.exposure_fx_forward import populate_exposure_fx_forward_additional_results
from ingot.adapters.report_inputs.exposure_fx_option import populate_exposure_fx_option_additional_results
from ingot.adapters.report_inputs.exposure_fx_source import (
    _source_fx_options, _validate_source_portfolio,
)
from ingot.adapters.scenario_inputs.exposure_path_market import (
    ExposurePathMarketError, build_exposure_path_market,
)
from ingot.adapters.scenario_inputs.exposure_scenario_context import ExposureScenarioContext
from ingot.adapters.scenario_inputs.exposure_path_pricing import price_original_exposure_paths
from ingot.adapters.scenario_inputs.exposure_fx_paths import _source_request
from ingot.adapters.scenario_inputs.exposure_endpoint_xva import (
    build_endpoint_xva_report, read_ore_netting_assignments, render_endpoint_xva_csv,
)
from ingot.exposure import CreditInputs
from ingot.conventions.indices import make_index
from ingot.scenario_pricing.domestic_capfloor import price_domestic_capfloor_paths
from ingot.simulation.domestic_simulator import DOMESTIC_FACTOR_ORDER, simulate_domestic
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGMParams
from ingot.simulation.multicurrency import MultiCcyLgmParams
from ingot.simulation.random_streams import RandomStreamSpec


SOURCE = NATIVE_ROOT / 'Examples/Exposure/Input'


def _price(market, paths, models, **kwargs):
    return price_original_exposure_paths(ExposureScenarioContext(
        market, paths, models, **kwargs,
    ))


def _models(asof: date, rate_vol: float = 0.0, fx_vol: float = 0.12):
    rates = {currency: LGMParams.constant(
        rate_vol, 0.0, model_reference_date=asof,
        model_day_counter="ACT/365F", provenance="manual-exposure-path-test",
    ) for currency in ("EUR", "USD")}
    return MultiCcyLgmParams(
        rates, {"USD/EUR": ((), (fx_vol,))},
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )


def _paths(market, dates, *, count: int = 4, rate_vol: float = 0.0, fx_vol: float = 0.12):
    asof = market.assembly.asof
    ordered = tuple(sorted(set(dates)))
    grid = SimulationGrid(ordered, tuple((day-asof).days/365.0 for day in ordered), "ACT/365F")
    models = _models(asof, rate_vol, fx_vol)
    stream = RandomStreamSpec(42, len(ordered)-1, DOMESTIC_FACTOR_ORDER, tuple(range(count)))
    spot = market.assembly.roles["pricing"].local_to_eur("USD")
    paths = simulate_domestic(models, market.curves, spot, grid, stream,
                              "EUR", "USD", run_id=f"source-exposure-{market.assembly.entrypoint.stem}")
    return models, paths


def _capfloor_dates(market):
    case = read_raw_usd_capfloor_case(market.assembly.entrypoint)
    trade = case.trades[0]
    settings = ql.Settings.instance()
    previous_date, previous_mode = settings.evaluationDate, ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = ql.Date.from_date(case.asof)
        ql.IborCoupon.createAtParCoupons()
        index = make_index(trade.index_name, override=trade.index_override)
        schedule = ql.Schedule(
            ql.Date.from_date(trade.start), ql.Date.from_date(trade.end),
            ql.Period(trade.tenor), trade.calendar, trade.schedule_convention,
            trade.term_convention, trade.schedule_rule, trade.end_of_month,
        )
        coupons = ql.IborLeg(
            [trade.notional], schedule, index, trade.day_count,
            trade.payment_convention, [trade.fixing_days], [trade.gearing],
            [trade.spread], withIndexedCoupons=False,
        )
        dates = {case.asof}
        for cashflow in coupons:
            coupon = ql.as_floating_rate_coupon(cashflow)
            if coupon.date() <= ql.Date.from_date(case.asof):
                continue
            for qdate in (coupon.fixingDate(), coupon.date()):
                if qdate > ql.Date.from_date(case.asof):
                    dates.add(date(qdate.year(), qdate.month(), qdate.dayOfMonth()))
        return dates
    finally:
        settings.evaluationDate = previous_date
        (ql.IborCoupon.createAtParCoupons if previous_mode
         else ql.IborCoupon.createIndexedCoupons)()


def _fx_dates(market):
    request = _source_request(market)
    forwards, _ = _validate_source_portfolio(request)
    forward_source = populate_exposure_fx_forward_additional_results(
        replace(request, portfolio=tuple(forwards.values())), assembly=market.assembly)
    option_source = populate_exposure_fx_option_additional_results(
        request, assembly=market.assembly)
    option_terms, _ = _source_fx_options(request)
    dates = {market.assembly.asof}
    dates.update(item.maturity for item in forward_source.evaluations
                 if item.maturity and item.maturity > market.assembly.asof)
    dates.update(item.maturity for item in option_terms
                 if item.maturity > market.assembly.asof)
    return request, forward_source, option_source, dates


def _stage_fx_lifecycle_case(tmp_path, trade_id, *, position=None, premium=None):
    examples = tmp_path / "Examples"
    input_dir = examples / "Exposure" / "Input"
    input_dir.parent.mkdir(parents=True)
    from shutil import copytree
    copytree(SOURCE.parent.parent / "Input", examples / "Input")
    copytree(SOURCE, input_dir)
    portfolio = input_dir / "portfolio_fx.xml"
    root = ET.parse(portfolio).getroot()
    trade = next(node for node in root.findall("./Trade") if node.get("id") == trade_id)
    option_data = trade.find("./FxOptionData/OptionData")
    if position is not None:
        option_data.find("./LongShort").text = "Long" if position == 1 else "Short"
    if premium is not None:
        group = ET.SubElement(option_data, "Premiums")
        node = ET.SubElement(group, "Premium")
        ET.SubElement(node, "Amount").text = str(premium[0])
        ET.SubElement(node, "Currency").text = premium[1]
        ET.SubElement(node, "PayDate").text = premium[2].isoformat()
    ET.ElementTree(root).write(portfolio, encoding="utf-8", xml_declaration=True)
    return input_dir / "ore_fx.xml"


@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original Exposure snapshot unavailable")
def test_original_capfloor_collar_path_marks_and_paid_ledger():
    market = build_exposure_path_market(SOURCE / "ore_capfloor.xml")
    models, paths = _paths(market, _capfloor_dates(market), fx_vol=0.0)
    context = ExposureScenarioContext(market, paths, models)
    assert context.market is market and context.paths.identity == paths.identity
    fixing_date = market.assembly.asof - timedelta(days=1)
    fixings = {fixing_date: 0.0125}
    fixing_context = ExposureScenarioContext(market, paths, models, fixings)
    fixings.clear()
    assert fixing_context.historical_fixings == {fixing_date: 0.0125}
    with pytest.raises(TypeError):
        fixing_context.historical_fixings[fixing_date] = 0.02
    result = price_original_exposure_paths(context)
    deterministic = price_original_exposure_capfloors(
        SOURCE / "ore_capfloor.xml", assembly=market.assembly)
    source_npvs = {trade.trade_id: trade.eur_npv for trade in deterministic.trades}
    assert result.trade_ids == ("cap_01", "floor_01", "collar_02")
    for trade_id, npv in source_npvs.items():
        assert result.marks_eur[trade_id][0] == pytest.approx(npv, abs=1e-7)
        assert result.marks_eur[trade_id][-1] == pytest.approx(0.0, abs=1e-12)
    # Source positions are short cap, long floor, and cap-minus-floor collar.
    assert np.allclose(result.marks_eur["collar_02"],
                       -result.marks_eur["cap_01"]-result.marks_eur["floor_01"],
                       rtol=0, atol=1e-9)
    assert result.trade_mark_cube().trade_ids == result.trade_ids
    for trade_id in result.trade_ids:
        gain = result.deflated_gain(trade_id, paths)
        assert gain.shape == result.marks_eur[trade_id].shape
        assert gain[0] == pytest.approx(source_npvs[trade_id], abs=1e-7)
    with pytest.raises(ValueError, match="exactly match the pinned raw Exposure fixing file"):
        _price(market, paths, models, historical_fixings={})
    incomplete_models, incomplete_paths = _paths(
        market, {market.assembly.asof, market.assembly.asof+timedelta(days=1)})
    with pytest.raises(ValueError, match="scenario grid must include"):
        _price(market, incomplete_paths, incomplete_models)

    # With rate shocks, the exercised optionlets produce dated cash amounts;
    # the equalities below check contractual cap-minus-floor cancellation.
    shocked_models, shocked_paths = _paths(
        market, _capfloor_dates(market), count=32, rate_vol=0.01, fx_vol=0.0)
    shocked = _price(market, shocked_paths, shocked_models)
    assert np.any(shocked.paid_eur["cap_01"] != 0)
    assert np.any(shocked.paid_eur["floor_01"] != 0)
    assert np.allclose(shocked.paid_eur["collar_02"],
                       -shocked.paid_eur["cap_01"]-shocked.paid_eur["floor_01"],
                       rtol=0, atol=1e-8)


@pytest.mark.parametrize("case", ("fx", "capfloor"))
@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original Exposure snapshot unavailable")
def test_original_fx_and_capfloor_path_marks_feed_endpoint_xva_report(case):
    entrypoint = SOURCE / f"ore_{case}.xml"
    market = build_exposure_path_market(entrypoint)
    dates = (_fx_dates(market)[-1] if case == "fx" else _capfloor_dates(market))
    models, paths = _paths(market, dates, count=16, rate_vol=0.01, fx_vol=0.12)
    values = _price(market, paths, models)
    portfolio = market.assembly.source_files["portfolioFile"]
    assignments = read_ore_netting_assignments(
        portfolio, values.trade_ids,
        expected_sha256=market.assembly.source_sha256["portfolioFile"],
    )
    selected_dates = (paths.grid.calendar_dates[0], paths.grid.calendar_dates[len(paths.grid.calendar_dates)//2])
    credit = CreditInputs(
        selected_dates, (1.0, 0.97), (1.0, 0.98), 0.4, 0.4,
        paths.grid.model_clock, "synthetic:test-only",
    )
    netting_set = assignments.netting_sets[0]
    report = build_endpoint_xva_report(
        values, paths, assignments, credit, netting_set=netting_set,
    )
    assert report.scope == "supplied_paths_uncollateralized_endpoint_no_mpor"
    assert report.raw_profile.identity == report.deflated_profile.identity == paths.identity
    assert report.adjustment.cva == pytest.approx(sum(report.cva_by_interval), abs=1e-12)
    assert report.adjustment.dva == pytest.approx(sum(report.dva_by_interval), abs=1e-12)
    rows = render_endpoint_xva_csv(report).splitlines()
    assert rows[0].startswith("NettingSet,Date,EPE,ENE,PFE,DeflatedEPE")
    assert len(rows) == len(paths.grid.calendar_dates) + 1

    with pytest.raises(ValueError, match="differs from the source valuation"):
        read_ore_netting_assignments(
            portfolio, values.trade_ids, expected_sha256="0" * 64,
        )
    with pytest.raises(ValueError, match="must cover path trade IDs"):
        build_endpoint_xva_report(
            values, paths, replace(assignments, trade_ids=assignments.trade_ids[::-1]),
            credit, netting_set=netting_set,
        )


@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original Exposure snapshot unavailable")
def test_domestic_capfloor_applies_signed_gearing_spread_and_transformed_strike():
    market = build_exposure_path_market(SOURCE / "ore_capfloor.xml")
    case = read_raw_usd_capfloor_case(SOURCE / "ore_capfloor.xml")
    fixings, _ = _source_fixings(case)
    models, paths = _paths(market, _capfloor_dates(market), rate_vol=0.0, fx_vol=0.0)
    base = case.trades[0]
    variants = (
        replace(base, option_type="cap", cap_strike=0.02, floor_strike=None,
                gearing=1.0, spread=0.0),
        replace(base, option_type="cap", cap_strike=0.02, floor_strike=None,
                gearing=2.0, spread=0.01),
        replace(base, option_type="cap", cap_strike=0.02, floor_strike=None,
                gearing=-1.0, spread=0.01),
        replace(base, option_type="floor", cap_strike=None, floor_strike=0.02,
                gearing=-1.0, spread=0.01),
    )
    normal_vol = 0.015
    output = []

    def ql_expected(contract):
        settings = ql.Settings.instance()
        old_date, old_at_par = settings.evaluationDate, ql.IborCoupon.usingAtParCoupons()
        try:
            settings.evaluationDate = ql.Date.from_date(case.asof)
            ql.IborCoupon.createAtParCoupons()
            source_projection = market.assembly.roles["pricing"].index_curves[
                "USD-LIBOR-3M"]
            index = make_index(contract.index_name,
                forwarding_curve=ql.YieldTermStructureHandle(source_projection),
                override=contract.index_override)
            schedule = ql.Schedule(
                ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
                ql.Period(contract.tenor), contract.calendar,
                contract.schedule_convention, contract.term_convention,
                contract.schedule_rule, contract.end_of_month)
            leg = ql.IborLeg(
                [contract.notional], schedule, index, contract.day_count,
                contract.payment_convention, [contract.fixing_days],
                [contract.gearing], [contract.spread], withIndexedCoupons=False)
            total = 0.0
            for cashflow in leg:
                coupon = ql.as_floating_rate_coupon(cashflow)
                if coupon.date() <= ql.Date.from_date(case.asof):
                    continue
                fixing = date(coupon.fixingDate().year(), coupon.fixingDate().month(),
                              coupon.fixingDate().dayOfMonth())
                payment = date(coupon.date().year(), coupon.date().month(),
                               coupon.date().dayOfMonth())
                if fixing <= case.asof:
                    forward = float(fixings[fixing])
                    stddev = 0.0
                else:
                    value_date = index.valueDate(coupon.fixingDate())
                    forecast_end = index.valueDate(index.fixingDate(coupon.accrualEndDate()))
                    index_accrual = index.dayCounter().yearFraction(value_date, forecast_end)
                    value_py = date(value_date.year(), value_date.month(), value_date.dayOfMonth())
                    end_py = date(forecast_end.year(), forecast_end.month(), forecast_end.dayOfMonth())
                    forward = (market.usd_projection.discount_date(value_py)
                               / market.usd_projection.discount_date(end_py) - 1.0) / index_accrual
                    stddev = abs(contract.gearing) * normal_vol * np.sqrt(
                        market.curves["USD"].time_from_date(fixing))
                adjusted_forward = contract.gearing * forward + contract.spread
                strike = (contract.cap_strike if contract.option_type == "cap"
                          else contract.floor_strike)
                option = ql.Option.Call if contract.option_type == "cap" else ql.Option.Put
                unit = ql.bachelierBlackFormula(option, strike, adjusted_forward, stddev)
                total += (contract.position * contract.notional * coupon.accrualPeriod()
                          * market.curves["USD"].discount_date(payment) * unit)
            return total
        finally:
            settings.evaluationDate = old_date
            (ql.IborCoupon.createAtParCoupons if old_at_par
             else ql.IborCoupon.createIndexedCoupons)()

    for contract in variants:
        requested_strikes = []
        values = price_domestic_capfloor_paths(
            contract, paths, models, market.curves, market.curves["USD"],
            market.usd_projection,
            lambda _observation, _fixing, strike: requested_strikes.append(strike) or normal_vol,
            fixings,
        )
        assert values.marks[0, 0] == pytest.approx(ql_expected(contract), abs=1e-7)
        output.append(float(values.marks[0, 0]))
        transformed_strike = ((contract.cap_strike if contract.cap_strike is not None
                               else contract.floor_strike) - contract.spread) / contract.gearing
        assert requested_strikes
        assert requested_strikes == pytest.approx(
            [transformed_strike] * len(requested_strikes), abs=1e-15)

    assert len({round(value, 6) for value in output}) > 2
    with pytest.raises(ValueError, match="gearing must be finite and nonzero"):
        replace(base, gearing=0.0)


@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original Exposure snapshot unavailable")
def test_original_fx_forward_options_and_matured_rows():
    market = build_exposure_path_market(SOURCE / "ore_fx.xml")
    request, forward_source, option_source, dates = _fx_dates(market)
    models, paths = _paths(market, dates)
    result = _price(market, paths, models)
    assert result.trade_ids == (
        "FXFWD_EURUSD_10Y", "FX_CALL_OPTION_EURUSD_10Y",
        "FX_PUT_OPTION_EURUSD_10Y", "FXFWD_MATURING", "FX_CALL_MATURING",
    )
    npv_base = {row.trade_id: row.npv_base for row in forward_source.pricing.valuations}
    npv_base.update({row.trade_id: row.npv_base for row in option_source.evaluations})
    for trade_id in ("FXFWD_EURUSD_10Y", "FX_CALL_OPTION_EURUSD_10Y",
                     "FX_PUT_OPTION_EURUSD_10Y"):
        assert result.marks_eur[trade_id][0] == pytest.approx(npv_base[trade_id], abs=1e-7)
    assert result.settled_trade_ids == ("FXFWD_MATURING",)
    assert result.expired_trade_ids == ("FX_CALL_MATURING",)
    for trade_id in ("FXFWD_MATURING", "FX_CALL_MATURING"):
        assert np.count_nonzero(result.marks_eur[trade_id]) == 0
        assert np.count_nonzero(result.paid_eur[trade_id]) == 0
    forward_pay = next(item.maturity for item in forward_source.evaluations
                       if item.trade_id == "FXFWD_EURUSD_10Y")
    assert np.any(result.paid_eur["FXFWD_EURUSD_10Y"][result.dates.index(forward_pay)] != 0)
    expiry = next(item.expiry for item in option_source.evaluations
                  if item.trade_id == "FX_CALL_OPTION_EURUSD_10Y")
    expiry_row = result.dates.index(expiry)
    assert np.count_nonzero(result.marks_eur["FX_CALL_OPTION_EURUSD_10Y"][expiry_row]) == 0
    assert np.any(result.paid_eur["FX_CALL_OPTION_EURUSD_10Y"][expiry_row] > 0)
    assert np.any(result.paid_eur["FX_PUT_OPTION_EURUSD_10Y"][expiry_row] > 0)


@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original Exposure snapshot unavailable")
def test_short_fx_option_position_is_preserved_on_domestic_paths(tmp_path):
    market = build_exposure_path_market(_stage_fx_lifecycle_case(
        tmp_path, "FX_CALL_OPTION_EURUSD_10Y", position=-1))
    _, _forwards, option_source, dates = _fx_dates(market)
    models, paths = _paths(market, dates, count=8)
    result = _price(market, paths, models)
    valuation = next(item for item in option_source.evaluations
                     if item.trade_id == "FX_CALL_OPTION_EURUSD_10Y")
    assert valuation.npv_base < 0
    assert result.marks_eur[valuation.trade_id][0] == pytest.approx(
        valuation.npv_base, abs=1e-7)
    assert np.all(result.marks_eur[valuation.trade_id][0] < 0)
    initial_marks = result.marks_eur[valuation.trade_id][0]
    epe0 = float(np.maximum(initial_marks, 0.0).mean())
    ene0 = float(np.maximum(-initial_marks, 0.0).mean())
    assert epe0 == 0.0
    assert ene0 == pytest.approx(-valuation.npv_base, abs=1e-7)


@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original Exposure snapshot unavailable")
def test_expired_fx_option_keeps_outstanding_premium_on_domestic_paths(tmp_path):
    payment_date = date(2016, 3, 1)
    market = build_exposure_path_market(_stage_fx_lifecycle_case(
        tmp_path, "FX_CALL_MATURING", premium=(10_000, "EUR", payment_date)))
    _, _forwards, option_source, dates = _fx_dates(market)
    models, paths = _paths(market, dates, count=8)
    result = _price(market, paths, models)
    valuation = next(item for item in option_source.evaluations
                     if item.trade_id == "FX_CALL_MATURING")
    pay_row = result.dates.index(payment_date)
    assert valuation.expired and valuation.npv_base < 0
    assert result.marks_eur[valuation.trade_id][0] == pytest.approx(
        valuation.npv_base, abs=1e-7)
    assert valuation.trade_id in result.expired_trade_ids
    assert np.count_nonzero(result.marks_eur[valuation.trade_id][pay_row]) == 0
    assert np.all(result.paid_eur[valuation.trade_id][pay_row] == -10_000.0)


@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original Exposure snapshot unavailable")
def test_path_source_and_identity_fail_closed(tmp_path):
    market = build_exposure_path_market(SOURCE / "ore_fx.xml")
    _, _, _, dates = _fx_dates(market)
    models, paths = _paths(market, dates)
    result = _price(market, paths, models)
    changed = replace(paths, log_fx_spot=paths.log_fx_spot + 1e-4)
    with pytest.raises(ValueError, match="raw EUR/USD quote"):
        _price(market, changed, models)
    with pytest.raises(ValueError, match="exact source-priced path arrays"):
        result.deflated_gain("FX_CALL_OPTION_EURUSD_10Y", changed)

    altered_simulation = tmp_path / "simulation.xml"
    shutil.copyfile(market.simulation_file, altered_simulation)
    altered_simulation.write_text(altered_simulation.read_text() + "\n<!-- mutation -->\n")
    source_files = dict(market.source_files)
    source_files["simulation.xml"] = altered_simulation
    changed_market = replace(market, source_files=source_files)
    with pytest.raises(ExposurePathMarketError, match="simulation.xml"):
        _price(changed_market, paths, models)


@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original Exposure snapshot unavailable")
def test_fx_option_matured_contract_does_not_require_pre_asof_grid_date():
    market = build_exposure_path_market(SOURCE / "ore_fx.xml")
    asof = market.assembly.asof
    _, _, _, dates = _fx_dates(market)
    models, paths = _paths(market, dates)
    result = _price(market, paths, models)
    assert result.expired_trade_ids == ("FX_CALL_MATURING",)
    assert result.marks_eur["FX_CALL_MATURING"].shape == (len(dates), len(paths.identity.path_ids))
