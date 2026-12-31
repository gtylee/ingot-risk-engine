from datetime import date
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import csv

import QuantLib as ql
import pytest

from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import make_index
from ingot.domain import RunRequest, Swap, SwapLeg, ValuationContext
from ingot.market.contracts import compile_cashflow_specs, compile_capfloor_contracts
from ingot.market.curves import _make_helper_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market_types import IndexOverrideSpec
from ingot.adapters.ore_fx_conventions import (resolve_fx_spot_convention,
                                               resolve_fx_value_date)
from ingot.market.fixings import _project_asof_fixing
from ingot.market.build import build_market_from_snapshot
from ingot.market.evaluation import NAMED_INDEX_FORWARD, evaluate_cashflows
from ingot.pricing import price


def _qld(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


@pytest.mark.parametrize("name", ["GBP-LIBOR-3M", "USD-LIBOR-3M", "GBP-SONIA", "USD-SOFR"])
def test_asof_fixing_uses_shared_non_eur_index_factory(name: str) -> None:
    asof = date(2025, 2, 5)
    curve = ql.FlatForward(_qld(asof), 0.035, ql.Actual365Fixed())
    curve.enableExtrapolation()
    index = make_index(name, forwarding_curve=curve)
    value_date = index.valueDate(_qld(asof))
    maturity_date = index.maturityDate(value_date)
    accrual = index.dayCounter().yearFraction(value_date, maturity_date)
    expected = (curve.discount(value_date) / curve.discount(maturity_date) - 1.0) / accrual
    assert _project_asof_fixing(name, asof, curve) == pytest.approx(expected, abs=1e-14)


def test_swap_contract_compiler_resolves_usd_index_dates_from_registry(tmp_path: Path) -> None:
    asof = date(2025, 1, 6)
    fixed = SwapLeg(True, "USD", 1_000_000, "fixed", asof, date(2026, 1, 6),
                    "1Y", "TARGET", "Following", "Following", "30/360", fixed_rate=0.04)
    floating = SwapLeg(False, "USD", 1_000_000, "float", asof, date(2026, 1, 6),
                       "3M", "TARGET", "ModifiedFollowing", "ModifiedFollowing",
                       "ACT/360", index="USD-LIBOR-3M", fixing_days=2)
    request = RunRequest(
        ValuationContext(asof, "USD"),
        (Swap("USD_SWAP", "BANK", "NET", (fixed, floating)),),
        tmp_path, tmp_path / "Output", tmp_path / "market.txt", None,
        tmp_path / "curveconfig.xml", tmp_path / "conventions.xml",
        tmp_path / "todaysmarket.xml", "default", {},
    )
    rows = compile_cashflow_specs(request)
    float_rows = [row for row in rows if row.index is not None]
    assert float_rows
    assert all(row.index_value_date is not None and row.index_maturity_date is not None
               for row in float_rows)
    assert all(row.index_day_count == "Actual/360" for row in float_rows)


def test_capfloor_contract_compiler_uses_non_eur_index_and_trade_daycounts() -> None:
    from ingot.domain import CapFloorTrade

    trade = CapFloorTrade(
        "GBP_CAP", "BANK", "NET", "GBP", "GBP-LIBOR-3M", "cap", 1.0,
        1_000_000, 0.04, 0.0, 1.0, date(2025, 1, 2), date(2026, 1, 2),
        "3M", "UK", "Following", "Following", "ACT/365F", "ACT/365F", fixing_days=0,
    )
    compiled = compile_capfloor_contracts(ValuationContext(date(2025, 1, 2), "GBP"), (trade,))[0]
    index = ql.GBPLibor(ql.Period("3M"))
    assert compiled.currency == "GBP"
    assert compiled.index == "GBP-LIBOR-3M"
    assert compiled.optionlets[0].fixing_date == date(2025, 1, 2)
    assert compiled.optionlets[0].index_accrual == pytest.approx(
        index.dayCounter().yearFraction(_qld(date(2025, 1, 2)), _qld(date(2025, 4, 2)))
    )


def _curve_node(segment_type: str, convention_id: str,
                quote_ids: tuple[str, ...]) -> ET.Element:
    currency = quote_ids[0].split("/")[2]
    node = ET.fromstring(
        f"<YieldCurve><CurveId>TEST</CurveId><Currency>{currency}</Currency>"
        f"<InterpolationVariable>Discount</InterpolationVariable>"
        f"<InterpolationMethod>LogLinear</InterpolationMethod><YieldCurveDayCounter>A365F</YieldCurveDayCounter>"
        f"<Segments><Simple><Type>{segment_type}</Type><Conventions>{convention_id}</Conventions>"
        f"<Quotes>{''.join(f'<Quote>{quote}</Quote>' for quote in quote_ids)}</Quotes>"
        "</Simple></Segments></YieldCurve>"
    )
    return node


def _helper_request(tmp_path: Path, conventions_xml: str):
    conventions_file = tmp_path / "conventions.xml"
    conventions_file.write_text(conventions_xml, encoding="utf-8")
    return SimpleNamespace(
        conventions_file=conventions_file,
        context=SimpleNamespace(asof=date(2025, 2, 3)),
    )


def _resolved_curve_spec(tmp_path: Path, node: ET.Element,
                         conventions_xml: str, curve_id: str = "TEST"):
    request = _helper_request(tmp_path, conventions_xml)
    node.find("./CurveId").text = curve_id
    curve_config = tmp_path / "curveconfig.xml"
    curve_config.write_text(
        "<CurveConfiguration><YieldCurves>" + ET.tostring(node, encoding="unicode")
        + "</YieldCurves></CurveConfiguration>", encoding="utf-8")
    request.curve_config_file = curve_config
    return resolve_curve_specs(request, {curve_id})[curve_id]


def test_gbp_ois_helper_uses_explicit_index_spot_lag_and_daycounts(tmp_path: Path) -> None:
    quote_ids = ("IR_SWAP/RATE/GBP/0D/1D/1M",
                 "IR_SWAP/RATE/GBP/0D/1D/1Y",
                 "IR_SWAP/RATE/GBP/0D/1D/5Y")
    node = _curve_node("OIS", "GBP-OIS", quote_ids)
    spec = _resolved_curve_spec(tmp_path, node, """<Conventions><OIS><Id>GBP-OIS</Id>
        <SpotLag>0</SpotLag><Index>GBP-SONIA</Index><FixedDayCounter>A365F</FixedDayCounter>
        <EOM>false</EOM>
        <FixedCalendar>UK</FixedCalendar><FixedConvention>Following</FixedConvention>
        <FixedPaymentConvention>Following</FixedPaymentConvention></OIS></Conventions>""")
    values = dict(zip(quote_ids, (0.04, 0.04, 0.04)))
    curve = _make_helper_curve(date(2025, 2, 3), spec, values)
    assert curve.referenceDate() == _qld(date(2025, 2, 3))
    assert curve.discount(curve.maxDate()) > 0


def test_helper_curve_restores_quantlib_evaluation_date(tmp_path: Path) -> None:
    quote = "MM/RATE/GBP/0D/3M"
    spec = _resolved_curve_spec(
        tmp_path, _curve_node("Deposit", "GBP-DEP", (quote,)),
        "<Conventions><Deposit><Id>GBP-DEP</Id><IndexBased>true</IndexBased>"
        "<Index>GBP-LIBOR</Index></Deposit></Conventions>",
    )
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    sentinel = ql.Date(6, ql.June, 2001)
    settings.evaluationDate = sentinel
    try:
        curve = _make_helper_curve(date(2025, 2, 3), spec, {quote: 0.04})
        assert curve.referenceDate() == _qld(date(2025, 2, 3))
        assert settings.evaluationDate == sentinel
    finally:
        settings.evaluationDate = previous


@pytest.mark.parametrize("missing_field", ["Index", "SpotLag", "FixedDayCounter"])
def test_ois_helper_requires_source_conventions_instead_of_quote_currency_fallback(
    tmp_path: Path, missing_field: str,
) -> None:
    quote = "IR_SWAP/RATE/GBP/0D/1D/1Y"
    fields = {
        "Index": "<Index>GBP-SONIA</Index>",
        "SpotLag": "<SpotLag>0</SpotLag>",
        "FixedDayCounter": "<FixedDayCounter>A365F</FixedDayCounter>",
        "EOM": "<EOM>false</EOM>",
    }
    fields.pop(missing_field)
    with pytest.raises(UnsupportedInputError, match=f"requires explicit {missing_field}"):
        _resolved_curve_spec(
            tmp_path, _curve_node("OIS", "GBP-OIS", (quote,)),
        "<Conventions><OIS><Id>GBP-OIS</Id>" + "".join(fields.values()) + "</OIS></Conventions>",
        )


def test_deposit_helper_resolves_configured_index_family_and_quote_tenor(tmp_path: Path) -> None:
    quote = "MM/RATE/GBP/0D/3M"
    spec = _resolved_curve_spec(
        tmp_path, _curve_node("Deposit", "GBP-DEP", (quote,)),
        "<Conventions><Deposit><Id>GBP-DEP</Id><IndexBased>true</IndexBased>"
        "<Index>GBP-LIBOR</Index></Deposit></Conventions>",
    )
    curve = _make_helper_curve(date(2025, 2, 3), spec, {quote: 0.04})
    assert curve.discount(curve.maxDate()) > 0


def test_index_based_deposit_requires_explicit_index(tmp_path: Path) -> None:
    quote = "MM/RATE/GBP/0D/3M"
    with pytest.raises(UnsupportedInputError, match="requires explicit Index"):
        _resolved_curve_spec(
            tmp_path, _curve_node("Deposit", "GBP-DEP", (quote,)),
            "<Conventions><Deposit><Id>GBP-DEP</Id><IndexBased>true</IndexBased></Deposit></Conventions>",
        )


def test_selected_curve_resolves_source_ibor_index_override(tmp_path: Path) -> None:
    quote = "MM/RATE/GBP/0D/3M"
    curve_config = tmp_path / "curveconfig.xml"
    curve_config.write_text(
        "<CurveConfiguration><YieldCurves><YieldCurve><CurveId>GBP_TEST</CurveId>"
        "<Currency>GBP</Currency><Segments><Simple><Type>Deposit</Type>"
        "<Conventions>GBP-DEP</Conventions><Quotes><Quote>MM/RATE/GBP/0D/3M</Quote>"
        "</Quotes></Simple></Segments></YieldCurve></YieldCurves></CurveConfiguration>",
        encoding="utf-8")
    conventions_file = tmp_path / "conventions.xml"
    conventions_file.write_text(
        "<Conventions><Deposit><Id>GBP-DEP</Id><IndexBased>true</IndexBased>"
        "<Index>GBP-LIBOR</Index></Deposit><IborIndex><Id>GBP-LIBOR-3M</Id>"
        "<FixingCalendar>UK</FixingCalendar><DayCounter>A360</DayCounter>"
        "<SettlementDays>0</SettlementDays><BusinessDayConvention>ModifiedFollowing</BusinessDayConvention>"
        "<EndOfMonth>true</EndOfMonth></IborIndex></Conventions>", encoding="utf-8")
    specs = resolve_curve_specs(
        SimpleNamespace(curve_config_file=curve_config, conventions_file=conventions_file),
        {"GBP_TEST"})
    override = specs["GBP_TEST"].index_overrides["GBP-LIBOR-3M"]
    assert override == IndexOverrideSpec("GBP-LIBOR-3M", "UK", "A360", 0,
                                         "ModifiedFollowing", True)

    values = {quote: 0.04}
    selected_spec = specs["GBP_TEST"]
    baseline = _make_helper_curve(date(2025, 2, 3),
                                  replace(selected_spec, index_overrides={}), values)
    configured = _make_helper_curve(date(2025, 2, 3), selected_spec, values)
    assert configured.discount(configured.maxDate()) != pytest.approx(
        baseline.discount(baseline.maxDate()), abs=1e-12)


def test_selected_ibor_index_override_missing_required_field_fails_closed(tmp_path: Path) -> None:
    quote = "MM/RATE/GBP/0D/3M"
    curve_config = tmp_path / "curveconfig.xml"
    curve_config.write_text(
        "<CurveConfiguration><YieldCurves><YieldCurve><CurveId>GBP_TEST</CurveId>"
        "<Currency>GBP</Currency><Segments><Simple><Type>Deposit</Type>"
        "<Conventions>GBP-DEP</Conventions><Quotes><Quote>MM/RATE/GBP/0D/3M</Quote>"
        "</Quotes></Simple></Segments></YieldCurve></YieldCurves></CurveConfiguration>",
        encoding="utf-8")
    conventions_file = tmp_path / "conventions.xml"
    conventions_file.write_text(
        "<Conventions><Deposit><Id>GBP-DEP</Id><IndexBased>true</IndexBased>"
        "<Index>GBP-LIBOR</Index></Deposit><IborIndex><Id>GBP-LIBOR-3M</Id>"
        "<FixingCalendar>UK</FixingCalendar><DayCounter>A360</DayCounter>"
        "<SettlementDays>0</SettlementDays><BusinessDayConvention>Following</BusinessDayConvention>"
        "</IborIndex></Conventions>", encoding="utf-8")
    with pytest.raises(UnsupportedInputError, match="lacks EndOfMonth"):
        resolve_curve_specs(
            SimpleNamespace(curve_config_file=curve_config, conventions_file=conventions_file),
            {"GBP_TEST"})


def test_index_override_exact_fixing_regression_matches_independent_quantlib() -> None:
    asof = date(2016, 2, 5)
    override = IndexOverrideSpec("EUR-EURIBOR-6M", "TARGET", "A365F", 0,
                                 "ModifiedFollowing", False)
    q_asof = _qld(asof)
    independent = ql.IborIndex(
        "EUR-EURIBOR", ql.Period("6M"), 0, ql.EURCurrency(), ql.TARGET(),
        ql.ModifiedFollowing, False, ql.Actual365Fixed(),
    )
    value_date = independent.valueDate(q_asof)
    maturity = independent.maturityDate(value_date)
    accrual = independent.dayCounter().yearFraction(value_date, maturity)
    expected = 0.021176167203461313
    curve = ql.DiscountCurve(
        [value_date, maturity], [1.0, 1.0 / (1.0 + expected * accrual)],
        ql.Actual365Fixed(), ql.TARGET())
    curve.enableExtrapolation()

    corrected = _project_asof_fixing("EUR-EURIBOR-6M", asof, curve, override=override)
    default = _project_asof_fixing("EUR-EURIBOR-6M", asof, curve)
    independent_fixing = ((curve.discount(value_date) / curve.discount(maturity) - 1.0)
                           / accrual)
    assert corrected == pytest.approx(expected, abs=1e-15)
    assert corrected == pytest.approx(independent_fixing, abs=1e-15)
    assert default == pytest.approx(0.020886082721222117, abs=1e-15)
    resolved = make_index("EUR-EURIBOR-6M", override=override)
    assert resolved.fixingDays() == 0
    assert resolved.dayCounter().name() == "Actual/365 (Fixed)"
    assert resolved.fixingCalendar().name() == "TARGET"


def test_explicit_overnight_iborindex_override_fails_closed() -> None:
    with pytest.raises(ValueError, match="index override ID"):
        IndexOverrideSpec("USD-SOFR", "TARGET", "A360", 0,
                          "ModifiedFollowing", False)


@pytest.mark.parametrize("recipe", ["deposit", "direct-zero"])
@pytest.mark.parametrize("currency,family", [("USD", "LIBOR"), ("ZAR", "LOCALTERM")])
def test_non_eur_renamed_curve_override_flows_through_helper_dates_fixing_and_npv(
    tmp_path: Path, recipe: str, currency: str, family: str,
) -> None:
    asof = date(2016, 2, 5)
    calendar_name = "TARGET" if currency == "USD" else "ZA"
    independent_calendar = ql.TARGET() if currency == "USD" else ql.SouthAfrica()
    index_family = f"{currency}-{family}"
    index_name = f"{index_family}-6M"
    curve_id = f"{currency}_REFERENCE_RENAMED"
    quote_id = (f"MM/RATE/{currency}/0D/6M" if recipe == "deposit" else
                f"ZERO/RATE/{currency}/{curve_id}/A365F/1Y")
    market_data = tmp_path / "market.txt"
    market_data.write_text(f"20160205 {quote_id} 0.021\n", encoding="utf-8")
    conventions = tmp_path / "conventions.xml"
    zero_conventions = (f"""<Zero><Id>{currency}-ZERO</Id><TenorBased>true</TenorBased>
      <DayCounter>A365F</DayCounter><Compounding>Continuous</Compounding>
      <CompoundingFrequency>Annual</CompoundingFrequency><TenorCalendar>{calendar_name}</TenorCalendar>
      <SpotLag>0</SpotLag><SpotCalendar>{calendar_name}</SpotCalendar>
      <RollConvention>Following</RollConvention><EOM>false</EOM></Zero>"""
        if recipe == "direct-zero" else "")
    deposit_conventions = (f"""<Deposit><Id>{currency}-INDEX-DEP</Id><IndexBased>true</IndexBased>
      <Index>{index_family}</Index></Deposit>""" if recipe == "deposit" else "")
    conventions.write_text(f"""<Conventions>{zero_conventions}{deposit_conventions}
      <IborIndex><Id>{index_name}</Id><FixingCalendar>{calendar_name}</FixingCalendar>
        <DayCounter>A365F</DayCounter><SettlementDays>0</SettlementDays>
        <BusinessDayConvention>ModifiedFollowing</BusinessDayConvention><EndOfMonth>false</EndOfMonth>
      </IborIndex>
    </Conventions>""", encoding="utf-8")
    if recipe == "deposit":
        segments = f"""<Segments><Simple><Type>Deposit</Type><Conventions>{currency}-INDEX-DEP</Conventions>
          <Quotes><Quote>{quote_id}</Quote></Quotes></Simple></Segments>"""
    else:
        segments = f"""<Segments><Direct><Type>Zero</Type><Conventions>{currency}-ZERO</Conventions>
          <Quotes><Quote>{quote_id}</Quote></Quotes></Direct></Segments>"""
    curve_config = tmp_path / "curveconfig.xml"
    curve_config.write_text(f"""<CurveConfiguration><YieldCurves><YieldCurve>
      <CurveId>{curve_id}</CurveId><Currency>{currency}</Currency>
      <InterpolationVariable>Discount</InterpolationVariable><InterpolationMethod>LogLinear</InterpolationMethod>
      <YieldCurveDayCounter>A365F</YieldCurveDayCounter><Extrapolation>true</Extrapolation>
      <ExtrapolationMethod>ContinuousForward</ExtrapolationMethod>{segments}
      </YieldCurve></YieldCurves></CurveConfiguration>""", encoding="utf-8")
    market_config = tmp_path / "todaysmarket.xml"
    market_config.write_text(f"""<TodaysMarket><Configuration id="default">
      <DiscountingCurvesId>{currency}_DISC</DiscountingCurvesId><IndexForwardingCurvesId>{currency}_FWD</IndexForwardingCurvesId>
    </Configuration><DiscountingCurves id="{currency}_DISC"><DiscountingCurve currency="{currency}">Yield/{currency}/{curve_id}</DiscountingCurve></DiscountingCurves>
    <IndexForwardingCurves id="{currency}_FWD"><Index name="{index_name}">Yield/{currency}/{curve_id}</Index></IndexForwardingCurves>
    </TodaysMarket>""", encoding="utf-8")
    fixed = SwapLeg(True, currency, 1_000_000, "fixed", asof, date(2017, 2, 5),
                    "6M", calendar_name, "Following", "ModifiedFollowing", "A360", fixed_rate=0.02)
    floating = SwapLeg(False, currency, 1_000_000, "float", asof, date(2017, 2, 5),
                       "6M", calendar_name, "ModifiedFollowing", "ModifiedFollowing", "A360",
                       index=index_name, fixing_days=2, fixing_days_explicit=False)
    request = RunRequest(ValuationContext(asof, currency),
        (Swap(f"{currency}_RENAMED", "BANK", f"{currency}_NS", (fixed, floating)),), tmp_path,
        tmp_path / "Output", market_data, None, curve_config, conventions, market_config,
        "default", {}, True)
    snapshot = load_market_snapshot(request)
    assert snapshot.index_forward_curves == {index_name: curve_id}
    override = snapshot.index_overrides[index_name]
    assert override.settlement_days == 0 and override.day_counter == "A365F"
    market = build_market_from_snapshot(request, snapshot)
    old_eval = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _qld(asof)
    try:
        if recipe == "deposit":
            independent_quote = ql.QuoteHandle(ql.SimpleQuote(0.021))
            independent_helper = ql.DepositRateHelper(
                independent_quote, ql.Period("6M"), 0, independent_calendar,
                ql.ModifiedFollowing, False, ql.Actual365Fixed())
            independent_curve = ql.PiecewiseLogLinearDiscount(
                _qld(asof), [independent_helper], ql.Actual365Fixed())
        else:
            q_asof = _qld(asof)
            maturity = independent_calendar.advance(q_asof, ql.Period("1Y"), ql.Following, False)
            year_fraction = ql.Actual365Fixed().yearFraction(q_asof, maturity)
            discount = ql.InterestRate(0.021, ql.Actual365Fixed(), ql.Continuous,
                                       ql.Annual).discountFactor(year_fraction)
            independent_curve = ql.DiscountCurve(
                [q_asof, maturity], [1.0, discount], ql.Actual365Fixed(),
                ql.NullCalendar(), ql.LogLinear())
        independent_curve.enableExtrapolation()
        independent_curve.discount(independent_curve.maxDate())
        # Piecewise curves retain live RateHelpers and QuantLib can invalidate
        # them when the process-global evaluation date is restored below.
        # Freeze the independently bootstrapped nodes while the as-of date is
        # still active, so later checks use the same calibrated curve.
        independent_dates = list(independent_curve.dates())
        independent_discounts = [independent_curve.discount(day) for day in independent_dates]
        independent_curve = ql.DiscountCurve(
            independent_dates, independent_discounts, ql.Actual365Fixed(),
            ql.NullCalendar(), ql.LogLinear())
        independent_curve.enableExtrapolation()
    finally:
        ql.Settings.instance().evaluationDate = old_eval
    for day in (date(2016, 3, 5), date(2016, 7, 5), date(2016, 8, 5)):
        assert market.forwarding_curves[index_name].discount(_qld(day)) == pytest.approx(
            independent_curve.discount(_qld(day)), abs=1e-12)
    specs = compile_cashflow_specs(request, index_overrides=snapshot.index_overrides)
    float_specs = [row for row in specs if row.index]
    assert float_specs[0].fixing_date == asof
    independent_index = ql.IborIndex(
        index_family, ql.Period("6M"), 0, getattr(ql, f"{currency}Currency")(), independent_calendar,
        ql.ModifiedFollowing, False, ql.Actual365Fixed(),
        ql.YieldTermStructureHandle(independent_curve))
    first = independent_index.fixingDate(_qld(asof))
    value_date = independent_index.valueDate(first)
    maturity = independent_index.maturityDate(value_date)
    index_accrual = independent_index.dayCounter().yearFraction(value_date, maturity)
    assert float_specs[0].index_value_date == date(value_date.year(), value_date.month(), value_date.dayOfMonth())
    assert float_specs[0].index_maturity_date == date(maturity.year(), maturity.month(), maturity.dayOfMonth())
    assert float_specs[0].index_accrual == pytest.approx(index_accrual, abs=1e-14)

    evaluated = evaluate_cashflows(request, specs, market, projection_mode=NAMED_INDEX_FORWARD)
    first_float = next(row for row in evaluated if row.trade_id == f"{currency}_RENAMED" and row.leg_no == 1)
    q_asof = _qld(asof)
    start, end = independent_index.valueDate(q_asof), independent_index.maturityDate(
        independent_index.valueDate(q_asof))
    independent_fixing = (independent_curve.discount(start)
                          / independent_curve.discount(end) - 1.0) / index_accrual
    assert market.fixings[(index_name, asof)] == pytest.approx(independent_fixing, abs=1e-14)
    assert first_float.fixing_value == pytest.approx(independent_fixing, abs=1e-14)

    # Independently value coupon cashflows from the source-built QL curves and
    # the explicit index: market pricing must use the renamed curve's custom index.
    manual_npv = 0.0
    for row in evaluated:
        leg = request.portfolio[0].legs[row.leg_no]
        rate = leg.fixed_rate
        if leg.leg_type == "float":
            q_fix = independent_index.fixingDate(_qld(row.accrual_start))
            q_value = independent_index.valueDate(q_fix)
            q_maturity = independent_index.maturityDate(q_value)
            index_fraction = independent_index.dayCounter().yearFraction(q_value, q_maturity)
            rate = ((independent_curve.discount(q_value)
                     / independent_curve.discount(q_maturity) - 1.0)
                    / index_fraction + leg.spread)
        accrual = ql.Actual360().yearFraction(_qld(row.accrual_start), _qld(row.accrual_end))
        amount = (-1.0 if leg.payer else 1.0) * leg.notional * rate * accrual
        manual_npv += amount * market.discount_curves[currency].discount(_qld(row.pay_date))
    priced = price(request.context, request.portfolio, evaluated, market)
    assert priced.npvs[f"{currency}_RENAMED"] == pytest.approx(manual_npv, abs=5e-12)

    # Independently exercise the public raw loader and CLI. No typed request
    # or calibrated market is passed to the engine from the test.
    legs = []
    for leg in (fixed, floating):
        data = (f"<FixedLegData><Rates><Rate>{leg.fixed_rate}</Rate></Rates></FixedLegData>"
                if leg.leg_type == "fixed" else
                f"<FloatingLegData><Index>{index_name}</Index><Spreads><Spread>0</Spread>"
                "</Spreads><IsInArrears>false</IsInArrears></FloatingLegData>")
        legs.append(f"""<LegData>
          <LegType>{'Fixed' if leg.leg_type == 'fixed' else 'Floating'}</LegType>
          <Payer>{str(leg.payer).lower()}</Payer><Currency>{leg.currency}</Currency>
          <Notionals><Notional>{leg.notional}</Notional></Notionals>
          <DayCounter>{leg.day_count}</DayCounter>
          <PaymentConvention>{leg.payment_convention}</PaymentConvention>{data}
          <ScheduleData><Rules><StartDate>{leg.start:%Y%m%d}</StartDate>
          <EndDate>{leg.end:%Y%m%d}</EndDate><Tenor>{leg.tenor}</Tenor>
          <Calendar>{leg.calendar}</Calendar><Convention>{leg.convention}</Convention>
          <TermConvention>{leg.term_convention}</TermConvention><Rule>Forward</Rule>
          <EndOfMonth>false</EndOfMonth></Rules></ScheduleData></LegData>""")
    raw_input = tmp_path / "Input"
    raw_input.mkdir()
    for source in (market_data, conventions, curve_config, market_config):
        (raw_input / source.name).write_bytes(source.read_bytes())
    (raw_input / "portfolio.xml").write_text(f"""<Portfolio>
      <Trade id="{currency}_RENAMED"><TradeType>Swap</TradeType>
      <Envelope><CounterParty>BANK</CounterParty><NettingSetId>{currency}_NS</NettingSetId>
      <AdditionalFields/></Envelope><SwapData>{''.join(legs)}</SwapData></Trade>
      </Portfolio>""")
    ore = raw_input / "ore.xml"
    ore.write_text(f"""<ORE><Setup>
      <Parameter name="asofDate">{asof.isoformat()}</Parameter>
      <Parameter name="inputPath">Input</Parameter><Parameter name="outputPath">Output</Parameter>
      <Parameter name="marketDataFile">market.txt</Parameter>
      <Parameter name="curveConfigFile">curveconfig.xml</Parameter>
      <Parameter name="conventionsFile">conventions.xml</Parameter>
      <Parameter name="marketConfigFile">todaysmarket.xml</Parameter>
      <Parameter name="portfolioFile">portfolio.xml</Parameter>
      <Parameter name="implyTodaysFixings">Y</Parameter>
      <Parameter name="useAtParCouponsTrades">N</Parameter>
      </Setup><Markets><Parameter name="pricing">default</Parameter></Markets>
      <Analytics><Analytic type="npv"><Parameter name="active">Y</Parameter>
      <Parameter name="baseCurrency">{currency}</Parameter>
      <Parameter name="outputFileName">npv.csv</Parameter></Analytic>
      <Analytic type="cashflow"><Parameter name="active">Y</Parameter>
      <Parameter name="outputFileName">flows.csv</Parameter></Analytic></Analytics></ORE>""")
    from ingot.adapters.ore_input import read_request
    from ingot.engine import run
    parsed = read_request(ore)
    assert parsed.portfolio[0].legs[1].index == index_name
    result = run(ore)
    assert result.npvs[f"{currency}_RENAMED"] == pytest.approx(manual_npv, abs=1e-9)
    with (tmp_path / "Output" / "npv.csv").open() as report:
        csv_rows = list(csv.DictReader(report))
    assert len(csv_rows) == 1
    assert float(csv_rows[0]["NPV"]) == pytest.approx(manual_npv, abs=1e-6)
    assert (tmp_path / "Output" / "flows.csv").is_file()

    # The same source-selected definitions must survive the typed native
    # adapter rather than being rejected or replaced by standard names.
    from ingot.adapters.native_request import native_swap_request_from_ore
    from ingot.adapters.ore_market_build import build_source_bound_market
    from ingot import IndexConventionRegistry, run as native_run
    imported_snapshot = load_market_snapshot(parsed)
    imported = native_swap_request_from_ore(
        parsed, imported_snapshot, build_source_bound_market(parsed, imported_snapshot))
    registry = imported.market.index_conventions
    assert registry.definitions[index_name] == override
    assert imported.market.index_convention_identity == registry.binding_identity
    with pytest.raises(ValueError, match="identity differs from registry"):
        replace(imported.market, index_conventions=IndexConventionRegistry())
    with pytest.raises(ValueError, match="identity differs from registry"):
        replace(imported.market, index_convention_identity="f" * 64)
    assert native_run(imported).pricing.npvs[f"{currency}_RENAMED"] == pytest.approx(
        manual_npv, abs=1e-8)

    if currency == "ZAR" and recipe == "deposit":
        # The same raw configured source also compiles to a native exact-event
        # stochastic book. Use strictly future fixings rather than freezing
        # an implied-today quote as if it were a source historical fixing.
        portfolio_path = raw_input / "portfolio.xml"
        text = portfolio_path.read_text().replace("20160205", "20160307").replace("20170205", "20170307")
        portfolio_path.write_text(text)
        source_request = read_request(ore)
        source_snapshot = load_market_snapshot(source_request)
        native = native_swap_request_from_ore(
            source_request, source_snapshot, build_source_bound_market(source_request, source_snapshot))
        from ingot import (AnalyticsSelection, ModelConfiguration, NativeScenarioConfiguration,
                           NativeCreditConfiguration, NativeNettingCredit)
        from ingot.credit import HazardRateNodes
        from ingot.simulation.lgm import LGMParams
        from ingot.aad_lgm import prepare_lgm_xva, evaluate_lgm_xva
        from ingot.aad import NumericalBackend
        import numpy as np
        horizon = date(2019, 2, 5)
        hazard = HazardRateNodes("BANK", asof, "ACT/365F", (asof, horizon),
                                 (.02, .02), "error", "synthetic source credit")
        own = HazardRateNodes("OWN", asof, "ACT/365F", (asof, horizon),
                               (.018, .018), "error", "synthetic own credit")
        native = replace(native,
            model=ModelConfiguration({currency: LGMParams.constant(
                .01, .03, model_reference_date=asof, model_day_counter="ACT/365F",
                provenance="manual-configured-source")}, {currency:curve_id},
                (currency,), (), ((1.,),), currency, "ACT/365F"),
            scenario=NativeScenarioConfiguration((asof, date(2016,9,5), date(2017,4,5)), 33, 17),
            credit=NativeCreditConfiguration((NativeNettingCredit(f"{currency}_NS", "BANK", hazard, own, .4, .4),)),
            analytics=AnalyticsSelection(pricing=False, cashflows=False, simulation=True, exposure=True, xva=True))
        expected = native_run(native)
        graph = evaluate_lgm_xva(prepare_lgm_xva(native), backend=NumericalBackend.numpy())
        np.testing.assert_allclose(graph.raw_marks, expected.exposure.raw_cube.marks.array, atol=1e-7, rtol=1e-12)
        np.testing.assert_allclose(graph.deflated_marks, expected.exposure.deflated_cube.values.array, atol=1e-7, rtol=1e-12)
        assert graph.cva[0] == pytest.approx(expected.xva.cva, abs=1e-7)
        assert graph.dva[0] == pytest.approx(expected.xva.dva, abs=1e-7)




def test_non_index_deposit_uses_explicit_calendar_and_day_count(tmp_path: Path) -> None:
    quote = "MM/RATE/CHF/0D/3M"
    spec = _resolved_curve_spec(
        tmp_path, _curve_node("Deposit", "CHF-DEP", (quote,)),
        "<Conventions><Deposit><Id>CHF-DEP</Id><IndexBased>false</IndexBased>"
        "<Calendar>UK</Calendar><Convention>ModifiedFollowing</Convention>"
        "<EOM>true</EOM><DayCounter>A365F</DayCounter><SettlementDays>2</SettlementDays>"
        "</Deposit></Conventions>",
    )
    curve = _make_helper_curve(date(2025, 2, 3), spec, {quote: 0.04})
    assert curve.discount(curve.maxDate()) > 0


@pytest.mark.parametrize("missing_field", ["Calendar", "Convention", "EOM", "DayCounter", "SettlementDays"])
def test_non_index_deposit_requires_explicit_source_conventions(
    tmp_path: Path, missing_field: str,
) -> None:
    quote = "MM/RATE/CHF/0D/3M"
    fields = {
        "Calendar": "<Calendar>UK</Calendar>",
        "Convention": "<Convention>ModifiedFollowing</Convention>",
        "EOM": "<EOM>true</EOM>",
        "DayCounter": "<DayCounter>A365F</DayCounter>",
        "SettlementDays": "<SettlementDays>2</SettlementDays>",
    }
    fields.pop(missing_field)

    with pytest.raises(UnsupportedInputError, match=f"requires explicit {missing_field}"):
        _resolved_curve_spec(
            tmp_path, _curve_node("Deposit", "CHF-DEP", (quote,)),
            "<Conventions><Deposit><Id>CHF-DEP</Id><IndexBased>false</IndexBased>"
            + "".join(fields.values()) + "</Deposit></Conventions>",
        )


def test_fx_convention_uses_ore_null_calendar_default_and_requires_spot_days(tmp_path: Path) -> None:
    request = _helper_request(
        tmp_path,
        "<Conventions><FX><Id>GBP-USD</Id><SpotDays>2</SpotDays>"
        "<SourceCurrency>GBP</SourceCurrency><TargetCurrency>USD</TargetCurrency>"
        "<PointsFactor>10000</PointsFactor></FX></Conventions>",
    )
    spec = resolve_fx_spot_convention(request.conventions_file, ("GBP", "USD"))
    assert spec.spot_days == 2
    assert spec.advance_calendar == ""
    assert resolve_fx_value_date(date(2025, 2, 3), spec) == date(2025, 2, 5)

    missing_spot_days = _helper_request(
        tmp_path,
        "<Conventions><FX><Id>GBP-USD</Id><SourceCurrency>GBP</SourceCurrency>"
        "<TargetCurrency>USD</TargetCurrency><PointsFactor>10000</PointsFactor></FX></Conventions>",
    )
    with pytest.raises(UnsupportedInputError, match="invalid SpotDays or PointsFactor"):
        resolve_fx_spot_convention(missing_spot_days.conventions_file, ("GBP", "USD"))


def test_fx_convention_duplicate_pair_resolution_matches_ore_generic_precedence(tmp_path: Path) -> None:
    path = tmp_path / "conventions.xml"
    path.write_text("""<Conventions>
      <FX><Id>Z-EUR-USD</Id><SpotDays>3</SpotDays>
        <SourceCurrency>EUR</SourceCurrency><TargetCurrency>USD</TargetCurrency>
        <PointsFactor>10000</PointsFactor><AdvanceCalendar>TARGET</AdvanceCalendar></FX>
      <FX><Id>FX-GENERIC-USD-EUR</Id><SpotDays>2</SpotDays>
        <SourceCurrency>USD</SourceCurrency><TargetCurrency>EUR</TargetCurrency>
        <PointsFactor>10000</PointsFactor><AdvanceCalendar>US</AdvanceCalendar></FX>
      <FX><Id>FX-GENERIC-EUR-USD</Id><SpotDays>1</SpotDays>
        <SourceCurrency>EUR</SourceCurrency><TargetCurrency>USD</TargetCurrency>
        <PointsFactor>10000</PointsFactor><AdvanceCalendar>UK</AdvanceCalendar></FX>
    </Conventions>""", encoding="utf-8")

    direct = resolve_fx_spot_convention(path, ("EUR", "USD"))
    inverse = resolve_fx_spot_convention(path, ("USD", "EUR"))
    assert (direct.identifier, direct.spot_days, direct.advance_calendar) == (
        "FX-GENERIC-EUR-USD", 1, "UK")
    assert (inverse.identifier, inverse.spot_days, inverse.advance_calendar) == (
        "FX-GENERIC-USD-EUR", 2, "US")
    assert resolve_fx_value_date(date(2025, 2, 3), inverse) >= date(2025, 2, 5)


def test_fx_convention_pair_fallback_uses_ore_ordered_identifier(tmp_path: Path) -> None:
    path = tmp_path / "conventions.xml"
    path.write_text("""<Conventions>
      <FX><Id>Z-PAIR</Id><SpotDays>3</SpotDays><SourceCurrency>EUR</SourceCurrency>
        <TargetCurrency>USD</TargetCurrency><PointsFactor>10000</PointsFactor></FX>
      <FX><Id>A-PAIR</Id><SpotDays>1</SpotDays><SourceCurrency>USD</SourceCurrency>
        <TargetCurrency>EUR</TargetCurrency><PointsFactor>10000</PointsFactor></FX>
    </Conventions>""", encoding="utf-8")
    selected = resolve_fx_spot_convention(path, ("EUR", "USD"))
    assert selected.identifier == "A-PAIR"
    assert selected.spot_days == 1


@pytest.mark.parametrize("tenor", ("2W", "3W"))
def test_chf_libor_short_week_deposit_uses_named_quantlib_index(tmp_path, tenor):
    # The pinned ORE CHF6M recipe asks for both 2W and 3W deposits.
    qid = f"MM/RATE/CHF/2D/{tenor}"
    index = make_index("CHF-LIBOR", tenor=tenor)
    expected = ql.CHFLibor(ql.Period(tenor))
    assert index.currency().code() == "CHF"
    assert index.tenor() == expected.tenor()
    assert index.fixingDays() == expected.fixingDays()
    day = ql.Date(3, 2, 2025)
    assert index.maturityDate(index.valueDate(day)) == expected.maturityDate(expected.valueDate(day))
    spec = _resolved_curve_spec(tmp_path, _curve_node("Deposit", "CHF-D", (qid,)),
        "<Conventions><Deposit><Id>CHF-D</Id><IndexBased>true</IndexBased>"
        "<Index>CHF-LIBOR</Index></Deposit></Conventions>")
    curve = _make_helper_curve(date(2025, 2, 3), spec, {qid: .0125})
    assert curve.discount(curve.maxDate()) > 0.


def test_empty_standard_swap_discount_resolves_native_self_curve(tmp_path):
    # Native YieldCurve::build sets an empty handle for either an empty
    # DiscountCurve or an explicit same-ID reference. No external curve may
    # be invented when the projection is explicitly different.
    quotes = ("IR_SWAP/RATE/SEK/2D/6M/2Y",
              "IR_SWAP/RATE/SEK/2D/6M/5Y")
    node = _curve_node("Swap", "SWEDISH-SWAP", quotes)
    discount = ET.SubElement(node, "DiscountCurve")
    projection = ET.SubElement(node.find("./Segments/Simple"), "ProjectionCurve")
    projection.text = "TEST"
    conventions = """<Conventions><Swap><Id>SWEDISH-SWAP</Id>
      <FixedCalendar>SS</FixedCalendar><FixedFrequency>Annual</FixedFrequency>
      <FixedConvention>MF</FixedConvention><FixedDayCounter>30/360</FixedDayCounter>
      <Index>SEK-STIBOR-6M</Index></Swap></Conventions>"""
    empty = _resolved_curve_spec(tmp_path, node, conventions)
    assert empty.discount_curve_id == "TEST"
    discount.text = "TEST"
    explicit = _resolved_curve_spec(tmp_path, node, conventions)
    assert empty == explicit
    values = dict(zip(quotes, (.024, .026)))
    a, b = (_make_helper_curve(date(2025, 2, 3), spec, values)
            for spec in (empty, explicit))
    assert a.discount(a.maxDate()) == b.discount(b.maxDate())
    discount.text = ""
    projection.text = "OTHER"
    wrong = _resolved_curve_spec(tmp_path, node, conventions)
    assert wrong.discount_curve_id is None
    with pytest.raises(UnsupportedInputError, match="no resolved discount dependency"):
        _make_helper_curve(date(2025, 2, 3), wrong, values)


@pytest.mark.parametrize("declared,canonical", [("7D", "1W"), ("12M", "1Y")])
def test_canonical_ore_declaration_controls_selected_raw_deposit(tmp_path, declared, canonical):
    quote = f"MM/RATE/USD/0D/{canonical}"
    spec = _resolved_curve_spec(
        tmp_path, _curve_node("Deposit", "CUSTOM-DEP", (quote,)),
        f"""<Conventions><Deposit><Id>CUSTOM-DEP</Id><IndexBased>true</IndexBased>
        <Index>USD-LIBOR</Index></Deposit><IborIndex><Id>USD-LIBOR-{declared}</Id>
        <FixingCalendar>US-SET</FixingCalendar><DayCounter>A365F</DayCounter>
        <SettlementDays>0</SettlementDays><BusinessDayConvention>Preceding</BusinessDayConvention>
        <EndOfMonth>false</EndOfMonth></IborIndex></Conventions>""")
    assert tuple(spec.index_overrides) == (f"USD-LIBOR-{canonical}",)
    asof = date(2025, 2, 3)
    actual = _make_helper_curve(asof, spec, {quote: .034})
    previous = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _qld(asof)
    try:
        helper = ql.DepositRateHelper(
            .034, ql.Period(canonical), 0, ql.UnitedStates(ql.UnitedStates.Settlement),
            ql.Preceding, False, ql.Actual365Fixed())
        expected = ql.PiecewiseLogLinearDiscount(_qld(asof), [helper], ql.Actual365Fixed())
        assert actual.maxDate() == expected.maxDate()
        assert actual.discount(actual.maxDate()) == pytest.approx(
            expected.discount(expected.maxDate()), abs=1e-13, rel=0.)
    finally:
        ql.Settings.instance().evaluationDate = previous
