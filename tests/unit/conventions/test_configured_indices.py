"""Explicit source index economics and history keys, independent of currency list."""
from dataclasses import replace
from datetime import date
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.ore_index_inputs import resolve_configured_index
from ingot.adapters.scenario_inputs.ore_exposure_calendar import (
    read_calendar_adjustments, resolve_process_calendar,
)
from ingot import (CalibrationRequest, calibrate_market, SwaptionVolRecipe,
                   SwapIndexCalibrationConvention, FlatCurve)
from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.indices import IndexOverrideSpec, make_index, resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market.native_calibration_types import (
    DepositSegment, FraSegment, OisSegment, TermSwapSegment, RateQuote,
    ResolvedDepositConventionSpec, ResolvedFraConventionSpec,
    ResolvedOisConventionSpec, ResolvedSwapConventionSpec, YieldCurveRecipe,
)
from ingot.market.native_curve_calibration import build_yield_curve
from ingot.market_builders.future_helper import _exact_history
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.ore_definitions.types import GridInput, PeriodSpec

ASOF = date(2024, 2, 29)
QASOF = ql.Date.from_date(ASOF)


@pytest.mark.parametrize("name,factory", [
    ("AUD-BBSW-3M", ql.Bbsw),
    ("CAD-CDOR-3M", ql.Cdor),
    ("ZAR-JIBAR-3M", ql.Jibar),
    ("PLN-WIBOR-3M", ql.Wibor),
])
def test_extended_standard_term_indexes_match_quantlib(name, factory):
    resolved = make_index(name)
    independent = factory(ql.Period("3M"))
    assert resolved.currency().code() == independent.currency().code()
    assert resolved.dayCounter().name() == independent.dayCounter().name()
    assert resolved.fixingDays() == independent.fixingDays()
    assert resolved.endOfMonth() == independent.endOfMonth()
    for day in (ql.Date(29, 2, 2024), ql.Date(30, 4, 2024),
                ql.Date(2, 7, 2024), ql.Date(20, 12, 2024)):
        assert resolved.isValidFixingDate(day) == independent.isValidFixingDate(day)
        if resolved.isValidFixingDate(day):
            assert resolved.valueDate(day) == independent.valueDate(day)
            assert resolved.maturityDate(resolved.valueDate(day)) == independent.maturityDate(independent.valueDate(day))


def test_source_unknown_requires_complete_explicit_configuration():
    root = ET.fromstring("""<Conventions><IborIndex><Id>ZAR-LOCAL-3M</Id>
        <FixingCalendar>ZA</FixingCalendar><DayCounter>A365F</DayCounter>
        <SettlementDays>1</SettlementDays><BusinessDayConvention>Preceding</BusinessDayConvention>
        <EndOfMonth>true</EndOfMonth></IborIndex>
        <OvernightIndex><Id>CAD-LOCAL</Id><FixingCalendar>CATO</FixingCalendar>
        <DayCounter>A365F</DayCounter><SettlementDays>0</SettlementDays>
        </OvernightIndex></Conventions>""")
    with pytest.raises(ValueError, match="unsupported index"):
        resolve_index("ZAR-LOCAL-3M")
    term, declaration = resolve_configured_index(root, "ZAR-LOCAL", tenor="3M")
    assert term.currency == "ZAR" and term.tenor == "3M" and term.fixing_days == 1
    assert term.business_day_convention == ql.Preceding and term.end_of_month
    assert declaration.identifier == "ZAR-LOCAL-3M"
    on, declaration = resolve_configured_index(root, "CAD-LOCAL", allow_overnight=True)
    assert on.overnight and on.tenor is None and on.currency == "CAD"
    assert declaration.overnight
    with pytest.raises(UnsupportedInputError, match="selected OvernightIndex override"):
        resolve_configured_index(root, "CAD-LOCAL")
    with pytest.raises(ValueError, match="does not accept a tenor"):
        resolve_configured_index(root, "CAD-LOCAL", tenor="3M", allow_overnight=True)
    with pytest.raises(ValueError, match="unsupported configured index currency"):
        IndexOverrideSpec("XYZ-LOCAL-3M", "ZA", "A360", 0, "F", False)
    root.find("IborIndex").remove(root.find("IborIndex/EndOfMonth"))
    with pytest.raises(UnsupportedInputError, match="lacks EndOfMonth"):
        resolve_configured_index(root, "ZAR-LOCAL", tenor="3M")


def test_configured_index_history_identity_isolated_and_restored():
    a_spec = IndexOverrideSpec("AUD-SAME-3M", "AU", "A360", 0, "MF", False)
    b_spec = IndexOverrideSpec("CAD-SAME-3M", "CA", "A360", 0, "MF", False)
    c_spec = replace(a_spec, settlement_days=2, fixing_calendar="CA")
    a = make_index(a_spec.identifier, override=a_spec)
    a_alias = make_index("aud-same", tenor="3M", override=a_spec)
    b = make_index(b_spec.identifier, override=b_spec)
    c = make_index(c_spec.identifier, override=c_spec)
    assert a.name().casefold() == a_alias.name().casefold()
    assert len({a.name().casefold(), b.name().casefold(), c.name().casefold()}) == 3
    # A -> B -> A and an exception inside B must neither affect A nor leave
    # B's temporary history installed. The QuantLib names are process-global.
    fixing = ql.Date(28, 2, 2024)
    try:
        a.addFixing(fixing, .011, True)
        b.addFixing(fixing, .022, True)
        c.addFixing(fixing, .033, True)
        with _exact_history(a, {fixing: .044}):
            assert a_alias.pastFixing(fixing) == .044
            with pytest.raises(RuntimeError, match="synthetic exception"):
                with _exact_history(b, {fixing: .055}):
                    assert a.pastFixing(fixing) == .044
                    assert b.pastFixing(fixing) == .055
                    assert c.pastFixing(fixing) == .033
                    raise RuntimeError("synthetic exception")
            assert b.pastFixing(fixing) == .022
            assert a_alias.pastFixing(fixing) == .044
        assert a.pastFixing(fixing) == .011
        assert b.pastFixing(fixing) == .022
        assert c.pastFixing(fixing) == .033
    finally:
        for index in (a, b, c):
            index.clearFixings()


def test_typed_native_custom_deposit_curve_matches_independent_ql():
    declaration = IndexOverrideSpec("ZAR-LOCAL-3M", "ZA", "A365F", 1, "P", False)
    rate = .078
    recipe = YieldCurveRecipe(
        curve_id="local-curve", currency="ZAR",
        segments=(DepositSegment(
            convention=ResolvedDepositConventionSpec(
                "local-deposit", True, index_name="ZAR-LOCAL"),
            quotes=(RateQuote("3M", "3M", rate, forward_start_days=1),),
        ),),
        index_overrides={declaration.identifier: declaration},
    )
    actual, receipt = build_yield_curve(ASOF, recipe, dependency_curves={})
    with source_curve_ql_state(ASOF):
        helper = ql.DepositRateHelper(rate, ql.Period("3M"), 1, ql.SouthAfrica(),
                                      ql.Preceding, False, ql.Actual365Fixed())
        oracle = ql.PiecewiseLogLinearDiscount(QASOF, [helper], ql.Actual365Fixed())
        expected = tuple((d.to_date(), oracle.discount(d)) for d in oracle.dates())
    assert tuple(d for d, _ in actual.knots) == tuple(d for d, _ in expected)
    np.testing.assert_allclose([df for _, df in actual.knots], [df for _, df in expected],
                               atol=2e-13, rtol=0)
    assert receipt.recipe.index_overrides[declaration.identifier] == declaration
    public = calibrate_market(request=CalibrationRequest(asof=ASOF, curves=(recipe,)))
    assert public.curve_calibration(recipe.curve_id).recipe == recipe
    with pytest.raises(UnsupportedInputError, match="does not yet carry explicit index conventions"):
        public.to_market_inputs()


def test_typed_native_custom_overnight_ois_matches_independent_ql():
    declaration = IndexOverrideSpec("CAD-LOCALON", "CA", "A365F", 0, overnight=True)
    terms = ResolvedOisConventionSpec(
        identifier="local-on", index_name=declaration.identifier, spot_lag=2,
        payment_lag=0, payment_frequency="Annual", payment_convention="Following",
        fixed_convention="ModifiedFollowing", fixed_day_counter="A365F", fixed_calendar=None,
        payment_calendar=None, rule="Backward", end_of_month=False)
    quotes = tuple(RateQuote(tenor, tenor, rate) for tenor, rate in
                   (("1Y", .036), ("3Y", .038), ("5Y", .04)))
    recipe = YieldCurveRecipe(
        curve_id="overnight", currency="CAD", segments=(OisSegment(terms, quotes),),
        index_overrides={declaration.identifier: declaration})
    actual, receipt = build_yield_curve(ASOF, recipe, dependency_curves={})
    with source_curve_ql_state(ASOF):
        index = ql.OvernightIndex("independent-CAD-on", 0, ql.CADCurrency(),
                                   ql.Canada(), ql.Actual365Fixed())
        helpers = [ql.OISRateHelper(
            2, ql.Period(q.tenor), q.rate, index, telescopicValueDates=True,
            paymentLag=0, paymentFrequency=ql.Annual, paymentCalendar=ql.Canada(),
            paymentConvention=ql.Following, endOfMonth=False,
            fixedCalendar=ql.Canada(), convention=ql.ModifiedFollowing,
            rule=ql.DateGeneration.Backward, fixedDayCount=ql.Actual365Fixed())
            for q in quotes]
        oracle = ql.PiecewiseLogLinearDiscount(QASOF, helpers, ql.Actual365Fixed())
        expected = tuple((d.to_date(), oracle.discount(d)) for d in oracle.dates())
    assert tuple(d for d, _ in actual.knots) == tuple(d for d, _ in expected)
    np.testing.assert_allclose([df for _, df in actual.knots], [df for _, df in expected],
                               atol=2e-13, rtol=0)
    assert len(receipt.cashflows) == len(quotes)


def test_shared_process_calendar_on_leap_year_and_explicit_adjustments(tmp_path):
    grid = GridInput("6,1M", "uniform", 6, PeriodSpec(1, "M", "1M"))
    base = ql.Australia()
    saturday = date(2024, 3, 2)
    custom_holiday = date(2024, 3, 4)
    file = tmp_path / "CalendarAdjustments.xml"
    file.write_text("""<CalendarAdjustments><Calendar name="AUS">
        <AdditionalHolidays><Date>2024-03-04</Date></AdditionalHolidays>
        <AdditionalBusinessDays><Date>2024-03-02</Date></AdditionalBusinessDays>
        </Calendar></CalendarAdjustments>""")
    source, _ = read_calendar_adjustments(file, ("AUD",))
    assert source == (("AUS", (custom_holiday,), (saturday,)),)
    adjusted = resolve_process_calendar(("AUD",), ASOF, grid, source)
    assert adjusted.isBusinessDay(ql.Date.from_date(saturday))
    assert adjusted.isHoliday(ql.Date.from_date(custom_holiday))
    assert base.isHoliday(ql.Date.from_date(saturday))
    assert base.isBusinessDay(ql.Date.from_date(custom_holiday))
    ten = ("AUD", "CAD", "GBP", "USD", "EUR", "CHF", "JPY", "NZD", "HKD", "SGD")
    joint = resolve_process_calendar(ten, ASOF, grid, ())
    independent = ql.JointCalendar([
        ql.Australia(), ql.Canada(), ql.UnitedKingdom(), ql.UnitedStates(ql.UnitedStates.Settlement),
        ql.TARGET(), ql.Switzerland(), ql.Japan(), ql.NewZealand(),
        ql.HongKong(), ql.Singapore()], ql.JoinHolidays)
    for shift in range(366):
        assert joint.isBusinessDay(QASOF + shift) == independent.isBusinessDay(QASOF + shift)
    null = resolve_process_calendar(("NullCalendar",), ASOF, grid, ())
    assert null.isBusinessDay(ql.Date.from_date(saturday))
    # Native ORE's parser intentionally discards the joint-rule spelling.
    may_day = ql.Date(1, 5, 2024)
    assert ql.TARGET().isHoliday(may_day) != ql.Canada().isHoliday(may_day)
    assert resolve_calendar("JoinBusinessDays(EUR,CAD)").isHoliday(may_day)
    assert resolve_process_calendar(("JoinBusinessDays(EUR,CAD)",), ASOF, grid, ()).isHoliday(may_day)


@pytest.mark.parametrize("roll,expected", [
    ("Modified Preceding", ql.ModifiedPreceding),
    ("Half Month Modified Following", ql.HalfMonthModifiedFollowing),
    ("NEAREST", ql.Nearest),
])
def test_source_roll_aliases(roll, expected):
    spec = IndexOverrideSpec("PLN-CUSTOM-3M", "PL", "A360", 1, roll, False)
    assert make_index(spec.identifier, override=spec).businessDayConvention() == expected


def test_custom_term_fra_and_swap_calibrate_independent_index():
    declaration = IndexOverrideSpec("ZAR-LOCAL-3M", "ZA", "A365F", 1, "P", False)
    deposit = DepositSegment(
        ResolvedDepositConventionSpec("deposit", True, index_name="ZAR-LOCAL"),
        (RateQuote("3m", "3M", .065, forward_start_days=1),))
    fra = FraSegment(
        ResolvedFraConventionSpec("forward", declaration.identifier),
        (RateQuote("3x6", "3M", .066, forward_start_tenor="3M"),))
    swap = TermSwapSegment(
        ResolvedSwapConventionSpec("term", declaration.identifier,
                                   "ZA", "Annual", "P", "A365F"),
        (RateQuote("2y", "2Y", .071), RateQuote("5y", "5Y", .074)))
    recipe = YieldCurveRecipe("custom-term", "ZAR", (deposit, fra, swap),
                             index_overrides={declaration.identifier: declaration})
    curve, evidence = build_yield_curve(ASOF, recipe)
    with source_curve_ql_state(ASOF, at_par_coupons=True):
        calendar = ql.SouthAfrica()
        index = ql.IborIndex("independent-ZAR-term", ql.Period("3M"), 1,
                             ql.ZARCurrency(), calendar, ql.Preceding, False,
                             ql.Actual365Fixed())
        helpers = [
            ql.DepositRateHelper(.065, ql.Period("3M"), 1, calendar,
                                 ql.Preceding, False, ql.Actual365Fixed()),
            ql.FraRateHelper(.066, ql.Period("3M"), index,
                             ql.Pillar.LastRelevantDate, ql.Date(), True),
        ]
        helpers.extend(ql.SwapRateHelper(
            q.rate, ql.Period(q.tenor), calendar, ql.Annual, ql.Preceding,
            ql.Actual365Fixed(), index, ql.QuoteHandle(), ql.Period(0, ql.Days),
            ql.YieldTermStructureHandle(), 1, ql.Pillar.LastRelevantDate,
            ql.Date(), False, False) for q in swap.quotes)
        expected_curve = ql.PiecewiseLogLinearDiscount(QASOF, helpers, ql.Actual365Fixed())
        expected = tuple((d.to_date(), expected_curve.discount(d)) for d in expected_curve.dates())
    assert tuple(d for d, _ in curve.knots) == tuple(d for d, _ in expected)
    np.testing.assert_allclose([df for _, df in curve.knots], [df for _, df in expected],
                               atol=2e-13, rtol=0)
    assert max(abs(p.residual) for p in evidence.pillars) < 1e-10


def test_surface_calibration_cannot_discard_selected_index_override():
    declaration = IndexOverrideSpec("CAD-CDOR-3M", "CA", "A360", 2, "MF", False)
    projection = YieldCurveRecipe(
        "projection", "CAD", (DepositSegment(
            ResolvedDepositConventionSpec("deposit", True, index_name="CAD-CDOR"),
            (RateQuote("3m", "3M", .036, forward_start_days=2),)),),
        index_overrides={declaration.identifier: declaration})
    discount = FlatCurve("discount", "CAD", .03, ASOF, date(2035, 2, 28), "A365F", True, "test")
    swap_index = SwapIndexCalibrationConvention(
        swap_index_name="CAD-CMS-5Y", floating_index_name=declaration.identifier,
        fixed_frequency="1Y", fixed_day_count="A365F",
        discount_curve_id="discount", projection_curve_id="projection")
    surface = SwaptionVolRecipe(
        surface_id="surface", asof=ASOF, option_tenors=("1Y", "2Y"),
        swap_tenors=("1Y", "5Y"), volatilities=((.006, .007), (.0065, .0075)),
        short_index=swap_index, long_index=swap_index, calendar="CA",
        business_day_convention="ModifiedFollowing", day_count="A365F", quote_type="Normal")
    with pytest.raises(UnsupportedInputError, match="surface/model calibration does not yet transport"):
        calibrate_market(request=CalibrationRequest(asof=ASOF, curves=(discount, projection),
                                                    swaption_surfaces=(surface,)))


@pytest.mark.parametrize("declaration_tenor,selected_tenor", [
    ("7D", "1W"),
    ("12M", "1Y"),
    ("28D", "4W"),
    ("8D", "1W1D"),
    ("13M", "1Y1M"),
])
def test_ore_canonical_configured_index_declared_period_identity(declaration_tenor, selected_tenor):
    from ingot.conventions.index_identity import canonical_index_declaration_id

    literal = f"USD-LIBOR-{declaration_tenor}"
    selected = f"USD-LIBOR-{selected_tenor}"
    definition = f"""<IborIndex><Id>{literal}</Id><FixingCalendar>US-SET</FixingCalendar>
          <DayCounter>A365F</DayCounter><SettlementDays>0</SettlementDays>
          <BusinessDayConvention>Preceding</BusinessDayConvention><EndOfMonth>true</EndOfMonth>
        </IborIndex>"""
    root = ET.fromstring(f"<Conventions>{definition}</Conventions>")
    resolved, spec = resolve_configured_index(root, selected)
    assert canonical_index_declaration_id(literal) == selected
    assert resolved.name == spec.identifier == selected
    assert resolved.fixing_days == 0 and resolved.day_count == "Actual/365 (Fixed)"
    assert resolved.business_day_convention == ql.Preceding
    assert resolved.end_of_month and resolved.currency == "USD"
    assert make_index(selected, override=spec).tenor() == ql.Period(declaration_tenor)
    # A canonical simple quote term constructs the same selected named
    # index. QuantLib io::short_period does not normalise a raw 7D/12M
    # deposit term (and compound selected strings parse to one unit).
    if selected_tenor in {"1W", "1Y", "4W"}:
        family, from_family = resolve_configured_index(root, "USD-LIBOR", tenor=selected_tenor)
        assert family == resolved and from_family == spec
    with pytest.raises(UnsupportedInputError, match="noncanonical selected index"):
        resolve_configured_index(root, "USD-LIBOR", tenor=declaration_tenor)
    # Literal selected names preserve the named market/fixing identity; do
    # not silently reinterpret noncanonical requests as a different binding.
    with pytest.raises(UnsupportedInputError, match="noncanonical selected index"):
        resolve_configured_index(root, literal)
    # Native ORE eagerly normalises IborIndex declarations when reading them;
    # two textual IDs may not represent different conventions for one key.
    duplicate = definition.replace(literal, selected)
    root = ET.fromstring(f"<Conventions>{definition}{duplicate}</Conventions>")
    with pytest.raises(UnsupportedInputError, match="duplicated"):
        resolve_configured_index(root, selected)


@pytest.mark.parametrize("declared,canonical", [("7D", "1W"), ("12M", "1Y")])
def test_native_typed_recipe_canonicalizes_declaration_keys(declared, canonical):
    raw_id = f"USD-LIBOR-{declared}"
    index_id = f"USD-LIBOR-{canonical}"
    spec = IndexOverrideSpec(raw_id, "US", "A365F", 0, "P", False)
    assert spec.identifier == index_id
    segment = DepositSegment(
        ResolvedDepositConventionSpec("deposit", True, index_name="USD-LIBOR"),
        (RateQuote("opaque-quote-id", canonical, .03, forward_start_days=0),))
    recipe = YieldCurveRecipe("configured", "USD", (segment,), index_overrides={raw_id: spec})
    assert dict(recipe.index_overrides) == {index_id: spec}
    from ingot.conventions.indices import resolve_index_from_map
    assert resolve_index_from_map(index_id, overrides={raw_id: spec}).fixing_days == 0
    with pytest.raises(ValueError, match="duplicate or mismatched"):
        resolve_index_from_map(index_id, overrides={raw_id: spec, index_id: spec})
    curve, evidence = build_yield_curve(ASOF, recipe)
    assert curve.knots[-1][1] > 0 and abs(evidence.pillars[0].residual) < 1e-10
    ambiguous = replace(segment, quotes=(RateQuote("opaque-quote-id", declared, .03, forward_start_days=0),))
    with pytest.raises(ValueError, match="noncanonical selected index"):
        build_yield_curve(ASOF, replace(recipe, segments=(ambiguous,)))
    with pytest.raises(ValueError, match="unique recipe index"):
        replace(recipe, index_overrides={raw_id: spec, index_id: spec})


@pytest.mark.parametrize("alias", [
    "MYR", "MY", "MYS", "PHP", "PH", "PHL", "IE", "IRL", "BE", "BEL", "BEF",
    "CO", "COL", "COP", "CY", "CYP", "GR", "GRC", "LU", "LUX", "LUF",
    "NL", "NLD", "PE", "PER", "PEN", "ES", "ESP", "FR", "FRF", "FRANCE",
])
def test_quant_ext_only_calendar_alias_fails_closed(alias):
    # These are explicit QuantExt calendars in the pinned ORE parser. A
    # similarly named SWIG class (now or in future) is not source parity.
    assert resolve_calendar(alias) is None
    declaration = IndexOverrideSpec("USD-CUSTOM-3M", alias, "A360", 0, "F", False)
    with pytest.raises(ValueError, match="unsupported index fixing calendar"):
        make_index(declaration.identifier, override=declaration)


@pytest.mark.parametrize("alias,calendar_name,stamp", [
    ("MYR", "Malaysia", date(2024, 2, 12)),  # CNY observed, omitted by pinned MYX
    ("PHP", "Philippines", date(2024, 4, 10)),  # Eid, omitted by pinned PHE
])
def test_known_quant_ext_calendar_mismatch_is_not_substituted(alias, calendar_name, stamp):
    # Pinned QuantExt calendar rules treat these weekdays as business days;
    # QL 1.44's actual market calendar observes additional holidays.
    if ql.__version__ == "1.44" and hasattr(ql, calendar_name):
        assert getattr(ql, calendar_name)().isHoliday(ql.Date.from_date(stamp))
    assert resolve_calendar(alias) is None
    grid = GridInput("3,1M", "uniform", 3, PeriodSpec(1, "M", "1M"))
    with pytest.raises(UnsupportedInputError, match="outside the supported source scope"):
        resolve_process_calendar((alias,), stamp, grid, ())
