from datetime import date
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import make_index
from ingot.domain import RunRequest, Swap, SwapLeg, ValuationContext
from ingot.market.contracts import compile_cashflow_specs, compile_capfloor_contracts
from ingot.market.curves import _make_helper_curve
from ingot.adapters.ore_market_snapshot import _curve_build_specs
from ingot.market_types import IndexOverrideSpec
from ingot.market.conventions import _fx_spot_convention
from ingot.market.fixings import _project_asof_fixing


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
    node = ET.fromstring(
        f"<YieldCurve><CurveId>TEST</CurveId><InterpolationVariable>Discount</InterpolationVariable>"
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


def test_gbp_ois_helper_uses_explicit_index_spot_lag_and_daycounts(tmp_path: Path) -> None:
    quote_ids = ("IR_SWAP/RATE/GBP/0D/1D/1M",
                 "IR_SWAP/RATE/GBP/0D/1D/1Y",
                 "IR_SWAP/RATE/GBP/0D/1D/5Y")
    node = _curve_node("OIS", "GBP-OIS", quote_ids)
    request = _helper_request(tmp_path, """<Conventions><OIS><Id>GBP-OIS</Id>
        <SpotLag>0</SpotLag><Index>GBP-SONIA</Index><FixedDayCounter>A365F</FixedDayCounter>
        <FixedCalendar>UK</FixedCalendar><FixedConvention>Following</FixedConvention>
        <FixedPaymentConvention>Following</FixedPaymentConvention></OIS></Conventions>""")
    quote_cfg = tuple((quote, quote.rsplit("/", 1)[1], False) for quote in quote_ids)
    values = dict(zip(quote_ids, (0.04, 0.04, 0.04)))
    curve = _make_helper_curve(request, node, quote_cfg, values)
    assert curve.referenceDate() == _qld(date(2025, 2, 3))
    assert curve.discount(curve.maxDate()) > 0


@pytest.mark.parametrize("missing_field", ["Index", "SpotLag", "FixedDayCounter"])
def test_ois_helper_requires_source_conventions_instead_of_quote_currency_fallback(
    tmp_path: Path, missing_field: str,
) -> None:
    quote = "IR_SWAP/RATE/GBP/0D/1D/1Y"
    fields = {
        "Index": "<Index>GBP-SONIA</Index>",
        "SpotLag": "<SpotLag>0</SpotLag>",
        "FixedDayCounter": "<FixedDayCounter>A365F</FixedDayCounter>",
    }
    fields.pop(missing_field)
    request = _helper_request(
        tmp_path,
        "<Conventions><OIS><Id>GBP-OIS</Id>" + "".join(fields.values()) + "</OIS></Conventions>",
    )
    with pytest.raises(UnsupportedInputError, match=f"requires explicit {missing_field}"):
        _make_helper_curve(request, _curve_node("OIS", "GBP-OIS", (quote,)),
                          ((quote, "1Y", False),), {quote: 0.04})


def test_deposit_helper_resolves_configured_index_family_and_quote_tenor(tmp_path: Path) -> None:
    quote = "MM/RATE/GBP/0D/3M"
    request = _helper_request(
        tmp_path,
        "<Conventions><Deposit><Id>GBP-DEP</Id><IndexBased>true</IndexBased>"
        "<Index>GBP-LIBOR</Index></Deposit></Conventions>",
    )
    curve = _make_helper_curve(request, _curve_node("Deposit", "GBP-DEP", (quote,)),
                              ((quote, "3M", False),), {quote: 0.04})
    assert curve.discount(curve.maxDate()) > 0


def test_index_based_deposit_requires_explicit_index(tmp_path: Path) -> None:
    quote = "MM/RATE/GBP/0D/3M"
    request = _helper_request(
        tmp_path,
        "<Conventions><Deposit><Id>GBP-DEP</Id><IndexBased>true</IndexBased></Deposit></Conventions>",
    )
    with pytest.raises(UnsupportedInputError, match="requires explicit Index"):
        _make_helper_curve(request, _curve_node("Deposit", "GBP-DEP", (quote,)),
                          ((quote, "3M", False),), {quote: 0.04})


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
    specs = _curve_build_specs(
        SimpleNamespace(curve_config_file=curve_config, conventions_file=conventions_file),
        {"GBP_TEST"})
    override = specs["GBP_TEST"].index_overrides["GBP-LIBOR-3M"]
    assert override == IndexOverrideSpec("GBP-LIBOR-3M", "UK", "A360", 0,
                                         "ModifiedFollowing", True)

    request = _helper_request(tmp_path, conventions_file.read_text(encoding="utf-8"))
    curve_node = ET.parse(curve_config).getroot().find("./YieldCurves/YieldCurve")
    values = {quote: 0.04}
    baseline = _make_helper_curve(request, curve_node, ((quote, "3M", False),), values)
    configured = _make_helper_curve(request, curve_node, ((quote, "3M", False),), values,
                                    index_overrides=specs["GBP_TEST"].index_overrides)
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
        _curve_build_specs(
            SimpleNamespace(curve_config_file=curve_config, conventions_file=conventions_file),
            {"GBP_TEST"})


def test_non_index_deposit_uses_explicit_calendar_and_day_count(tmp_path: Path) -> None:
    quote = "MM/RATE/CHF/0D/3M"
    request = _helper_request(
        tmp_path,
        "<Conventions><Deposit><Id>CHF-DEP</Id><IndexBased>false</IndexBased>"
        "<Calendar>UK</Calendar><Convention>ModifiedFollowing</Convention>"
        "<EOM>true</EOM><DayCounter>A365F</DayCounter><SettlementDays>2</SettlementDays>"
        "</Deposit></Conventions>",
    )
    curve = _make_helper_curve(request, _curve_node("Deposit", "CHF-DEP", (quote,)),
                              ((quote, "3M", False),), {quote: 0.04})
    assert curve.discount(curve.maxDate()) > 0


def test_fx_convention_uses_ore_null_calendar_default_and_requires_spot_days(tmp_path: Path) -> None:
    request = _helper_request(
        tmp_path,
        "<Conventions><FX><Id>GBP-USD</Id><SpotDays>2</SpotDays>"
        "<SourceCurrency>GBP</SourceCurrency><TargetCurrency>USD</TargetCurrency>"
        "<PointsFactor>10000</PointsFactor></FX></Conventions>",
    )
    spot_days, calendar = _fx_spot_convention(request, ("GBP", "USD"))
    assert spot_days == 2
    assert calendar.name() == "Null"

    missing_spot_days = _helper_request(
        tmp_path,
        "<Conventions><FX><Id>GBP-USD</Id><SourceCurrency>GBP</SourceCurrency>"
        "<TargetCurrency>USD</TargetCurrency><PointsFactor>10000</PointsFactor></FX></Conventions>",
    )
    with pytest.raises(UnsupportedInputError, match="requires explicit SpotDays"):
        _fx_spot_convention(missing_spot_days, ("GBP", "USD"))
