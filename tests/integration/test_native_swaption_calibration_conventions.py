"""Fresh pinned ORE helper premiums and fitted alphas, including a resolved stub."""
from datetime import date
from math import sqrt
import os
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from tests.fixtures.test_source_roots import NATIVE_ROOT, ORE_GIT_ROOT
from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
from ingot.calibration.lgm.pro_rata_fit import fit_pro_rata_lgm
from ingot.calibration.lgm.swaption import compile_instrument, normal_vol_from_price
from ingot.calibration.lgm.types import SwaptionQuote
from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention


def _native_rows(log, heading, count):
    start = next(i for i, line in enumerate(log) if heading in line)
    return [line.split(" : ")[-1].split() for line in log[start + 2:start + 2 + count]]


def _six_digits(value):
    # ORE's diagnostic prints six significant digits, not full model precision.
    return float(f"{value:.6g}")


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh native swaption comparison is opt-in")
@pytest.mark.parametrize("irregular", [False, True])
def test_native_eur_swaption_calibration_source_conventions(tmp_path, irregular):
    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ORE"))).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    examples = NATIVE_ROOT / "Examples"
    source = examples / "MinimalSetup/Input"
    target_root = tmp_path / "Examples"
    case = target_root / "MinimalSetup"
    shutil.copytree(examples / "Input", target_root / "Input")
    shutil.copytree(source, case / "Input")
    simulation = case / "Input/simulation.xml"
    sim_tree = ET.parse(simulation)
    sim_tree.find(".//Samples").text = "4"
    if irregular:
        # Deliberately make a final stub and select exactly the same curve
        # for discounting and forwarding, independently in the ORE source.
        eur = sim_tree.find(".//InterestRateModels/LGM[@ccy='EUR']")
        assert eur is not None
        eur.find("CalibrationSwaptions/Expiries").text = "2017-02-06"
        eur.find("CalibrationSwaptions/Terms").text = "2022-08-22"
        market_path = case / "Input/todaysmarket.xml"
        market_tree = ET.parse(market_path)
        market_tree.find(".//Index[@name='EUR-EURIBOR-6M']").text = "Yield/EUR/EUR1D"
        market_tree.write(market_path, encoding="utf-8", xml_declaration=True)
    sim_tree.write(simulation, encoding="utf-8", xml_declaration=True)
    subprocess.run([str(executable), "Input/ore.xml"], cwd=case, timeout=120,
                   capture_output=True, text=True, check=True)
    log = (case / "Output/log.txt").read_text().splitlines()
    # Candidate uses only raw unmodified market input, not native outputs.
    actual = build_minimal_setup_actual_eur_basket(source, through_date=date(2041, 1, 1))
    if not irregular:
        instruments = actual.basket.instruments
        model = resolve_minimal_setup_lgm_calibration(source, "EUR", actual.discount.source.day_counter)
        fit = fit_minimal_eur_ore_convention(actual, model, max_alpha=.2)
    else:
        first = actual.basket.instruments[0]
        provisional_quote = SwaptionQuote(
            "native-stub", date(2017, 2, 6), date(2017, 2, 8), date(2022, 8, 22),
            None, 0., True, volatility_reference_date=actual.discount.reference_date,
            volatility_day_counter="ACT/365F")
        provisional = compile_instrument(provisional_quote, actual.discount.reference_date,
                                         actual.discount, first.convention)
        # The original source is a 10% unshifted lognormal ATM quote, so
        # preserve its exact Black helper premium on conversion to normal.
        premium = provisional.annuity * ql.blackFormula(
            ql.Option.Call, provisional.forward, provisional.quote.strike,
            .1 * sqrt(provisional.quote_expiry_time), 1., 0.)
        vol = normal_vol_from_price(premium, provisional.forward, provisional.quote.strike,
                                    provisional.quote_expiry_time, provisional.annuity, True)
        from dataclasses import replace
        quote = replace(provisional_quote, normal_volatility=vol)
        implicit = compile_instrument(quote, actual.discount.reference_date,
                                      actual.discount, first.convention)
        explicit = compile_instrument(quote, actual.discount.reference_date,
                                      actual.discount, first.convention,
                                      projection_curve=actual.discount)
        assert implicit.forward == explicit.forward
        assert implicit.target_price == explicit.target_price
        instruments = (explicit,)
        fit = fit_pro_rata_lgm(instruments, actual.discount, actual.discount,
                              model_clock="ACT/360", kappa=.03, max_alpha=.2,
                              bracket_steps=48)
    count = len(instruments)
    assert count == (1 if irregular else 11)
    native_basket = _native_rows(log, ": Basket details:", count)
    native_fit = _native_rows(log, ": Calibration details (with time grid = calibration swaption expiries):", count)
    for instrument, alpha, row, calibration in zip(
            instruments, fit.alpha_values, native_basket, native_fit, strict=True):
        assert _six_digits(instrument.forward) == float(row[4])
        assert _six_digits(instrument.annuity) == float(row[5])
        assert _six_digits(instrument.target_price) == float(calibration[6])
        assert _six_digits(alpha) == float(calibration[8])
    assert max(abs(value) for value in fit.price_residuals) < 1e-8


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh native swaption comparison is opt-in")
def test_native_tagged_a360_surface_with_legacy_quotes_present(tmp_path):
    """Real ORE source selects the tagged quotes, even with legacy ones present."""
    from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
        build_exposure_ccs_ir_calibration_inputs, fit_exposure_ccs_ir_basket,
    )
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.ore_market_selection import resolve_market_roles

    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ORE"))).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    original = NATIVE_ROOT / "Examples"
    candidate = tmp_path / "candidate/Examples"
    native = tmp_path / "native/Examples"
    shutil.copytree(original / "Input", candidate / "Input")
    shutil.copytree(original / "Exposure/Input", candidate / "Exposure/Input")
    case = candidate / "Exposure/Input"
    simulation = case / "simulation_ccs.xml"
    tree = ET.parse(simulation)
    tree.find(".//Samples").text = "4"
    tree.write(simulation, encoding="utf-8", xml_declaration=True)
    entry = case / "ore_ccs.xml"
    tree = ET.parse(entry)
    tree.find("./Setup/Parameter[@name='logMask']").text = "255"
    tree.write(entry, encoding="utf-8", xml_declaration=True)

    # Create a new named quote family at +5%, leaving all untagged quotes
    # intact. Use a different variance-surface clock from the helper clock.
    configuration = candidate / "Input/curveconfig.xml"
    tree = ET.parse(configuration)
    node = next(node for node in tree.findall("./SwaptionVolatilities/SwaptionVolatility")
                if node.findtext("CurveId") == "EUR_SW_N")
    ET.SubElement(node, "QuoteTag").text = "TEST"
    node.find("DayCounter").text = "A360"
    tree.write(configuration, encoding="utf-8", xml_declaration=True)
    market = candidate / "Input/market_20160205.txt"
    tagged = []
    for line in market.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1].startswith("SWAPTION/RATE_NVOL/EUR/"):
            key = fields[1].replace("EUR/", "EUR/TEST/", 1)
            tagged.append(f"{fields[0]} {key} {float(fields[2]) * 1.05:.12g}")
    assert tagged
    with market.open("a") as stream:
        stream.write("\n" + "\n".join(tagged) + "\n")

    shutil.copytree(candidate, native)
    subprocess.run([str(executable), "Input/ore_ccs.xml"], cwd=native / "Exposure",
                   timeout=120, capture_output=True, text=True, check=True)
    assert not (candidate / "Exposure/Output").exists()
    log = (native / "Exposure/Output/ccs/log.txt").read_text().splitlines()
    assembly = assemble_exposure_market(entry)
    role = resolve_market_roles(ET.fromstring(entry.read_bytes()),
                                assembly.source_files["marketConfigFile"])["lgmcalibration"]
    selected = assembly.ccs_calibration_market
    surface = selected.swaption_surfaces["SwaptionVolatility/EUR/EUR_SW_N"]
    assert surface.quote_tag == "TEST"
    assert all("/TEST/" in key for key in surface.quote_keys)
    assert surface.surface.dayCounter().name() == "Actual/360"
    basket = build_exposure_ccs_ir_calibration_inputs(
        market=selected, role=role, source_files=assembly.source_files).baskets["IR:EUR"]
    fit = fit_exposure_ccs_ir_basket(basket)
    assert len(basket.instruments) == 11
    native_basket = _native_rows(log, ": Basket details:", 11)
    native_fit = _native_rows(log, ": Calibration details (with time grid = calibration swaption expiries):", 11)
    for instrument, alpha, row, calibration in zip(
            basket.instruments, fit.alpha_values, native_basket, native_fit, strict=True):
        assert instrument.volatility_day_counter == "ACT/365F"
        assert _six_digits(instrument.forward) == float(row[4])
        assert _six_digits(instrument.annuity) == float(row[5])
        assert _six_digits(instrument.quote.normal_volatility) == float(row[7])
        assert _six_digits(instrument.target_price) == float(calibration[6])
        assert _six_digits(alpha) == float(calibration[8])
    assert max(abs(value) for value in fit.price_residuals) < 1e-8


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh native swaption comparison is opt-in")
@pytest.mark.parametrize("variant", ["OIS", "AVERAGE-OIS", "DATED", "DATED_SINGLE"])
def test_native_exposure_overnight_and_dated_grid_conventions(tmp_path, variant):
    """Fresh ORE with both O/N modes or all four source date/period branches."""
    from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
        build_exposure_ccs_ir_calibration_inputs, fit_exposure_ccs_ir_basket,
    )
    from ingot.adapters.model_inputs.calibration_request_types import CalibrationDateSpec
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.ore_market_selection import resolve_market_roles
    from ingot.calibration.lgm.types import OvernightSwaptionConvention

    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ORE"))).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    original = NATIVE_ROOT / "Examples"
    candidate = tmp_path / "candidate/Examples"
    native = tmp_path / "native/Examples"
    shutil.copytree(original / "Input", candidate / "Input")
    shutil.copytree(original / "Exposure/Input", candidate / "Exposure/Input")
    case = candidate / "Exposure/Input"
    simulation = case / "simulation_ccs.xml"
    tree = ET.parse(simulation)
    tree.find(".//Samples").text = "4"
    if variant.startswith("DATED"):
        currency = "EUR"
        basket = tree.find(".//InterestRateModels/LGM[@ccy='EUR']/CalibrationSwaptions")
        expiries = [item.strip() for item in basket.findtext("Expiries").split(",")]
        terms = [item.strip() for item in basket.findtext("Terms").split(",")]
        if variant == "DATED_SINGLE":
            expiries, terms = ["2017-02-06"], ["2022-08-22"]
        else:
            # Keep all four coordinate branches. The maturity falls on Saturday,
            # exercising actual schedule adjustment.
            expiries[1], terms[2], expiries[3], terms[3] = (
                "2018-02-05", "2036-08-23", "2022-02-07", "2036-08-23")
        basket.find("Expiries").text = ", ".join(expiries)
        basket.find("Terms").text = ", ".join(terms)
    else:
        currency = "USD"
        conventions = candidate / "Input/conventions.xml"
        conv = ET.parse(conventions)
        # The raw input already contains both native OIS and AverageOIS
        # conventions. Replace only the two calibration swap-index references.
        for node in conv.findall("SwapIndex"):
            if node.findtext("Id") in {"USD-CMS-1Y", "USD-CMS-30Y"}:
                node.find("Conventions").text = f"USD-{variant}-CONVENTIONS"
        conv.write(conventions, encoding="utf-8", xml_declaration=True)
    tree.write(simulation, encoding="utf-8", xml_declaration=True)
    entry = case / "ore_ccs.xml"
    tree = ET.parse(entry)
    tree.find("./Setup/Parameter[@name='logMask']").text = "255"
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    shutil.copytree(candidate, native)
    subprocess.run([str(executable), "Input/ore_ccs.xml"], cwd=native / "Exposure",
                   timeout=120, capture_output=True, text=True, check=True)
    assert not (candidate / "Exposure/Output").exists()
    log = (native / "Exposure/Output/ccs/log.txt").read_text().splitlines()
    start = next(i for i, line in enumerate(log) if f": LGM {currency} calibration errors:" in line)
    log = log[start:]
    count = 1 if variant == "DATED_SINGLE" else 11
    native_basket = _native_rows(log, ": Basket details:", count)
    native_fit = _native_rows(log, ": Calibration details (with time grid = calibration swaption expiries):", count)

    assembly = assemble_exposure_market(entry)
    role = resolve_market_roles(ET.fromstring(entry.read_bytes()),
                                assembly.source_files["marketConfigFile"])["lgmcalibration"]
    selected = assembly.ccs_calibration_market
    bound = build_exposure_ccs_ir_calibration_inputs(
        market=selected, role=role, source_files=assembly.source_files).baskets[f"IR:{currency}"]
    fit = fit_exposure_ccs_ir_basket(bound)
    assert len(bound.instruments) == count
    if variant == "DATED_SINGLE":
        assert not fit.alpha_times
        assert not bound.request.parameters[0].knot_expiry_candidates
        assert isinstance(bound.request.targets[0].expiry, CalibrationDateSpec)
        assert isinstance(bound.request.targets[0].term, CalibrationDateSpec)
    elif variant == "DATED":
        targets = bound.request.targets
        assert isinstance(targets[1].expiry, CalibrationDateSpec)
        assert isinstance(targets[2].term, CalibrationDateSpec)
        assert isinstance(targets[3].expiry, CalibrationDateSpec)
        assert isinstance(targets[3].term, CalibrationDateSpec)
        assert bound.instruments[2].quote.swap_end == date(2036, 8, 25)
        assert bound.instruments[3].quote.swap_end == date(2036, 8, 25)
    else:
        expected = "compound" if variant == "OIS" else "simple_telescopic"
        assert all(isinstance(inst.convention, OvernightSwaptionConvention)
                   and inst.convention.averaging_method == expected
                   for inst in bound.instruments)
    for instrument, alpha, row, calibration in zip(
            bound.instruments, fit.alpha_values, native_basket, native_fit, strict=True):
        assert _six_digits(instrument.forward) == float(row[4])
        assert _six_digits(instrument.annuity) == float(row[5])
        assert _six_digits(instrument.target_price) == float(calibration[6])
        assert _six_digits(alpha) == float(calibration[8])
    assert max(abs(value) for value in fit.price_residuals) < 1e-8


def _check_mixed_helper_cashflows(*, instrument, source_vol, source_type, shift,
                                  discount, projection, projection_view, expiry_coordinate, term_coordinate,
                                  settlement_days=None):
    """Independent QL helper's actual schedule/coupon amounts, not log aggregates."""
    from ingot.conventions.indices import make_index
    from ingot.calibration.lgm.coupon_projection import projected_coupon_amount
    from ingot.calibration.lgm.types import OvernightSwaptionConvention

    convention = instrument.convention
    index = make_index(convention.profile.floating_index_name, forwarding_curve=projection)
    fixed_dc = {"ACT/365F": ql.Actual365Fixed(), "ACT/360": ql.Actual360(),
                "30/360": ql.Thirty360(ql.Thirty360.USA),
                "30/360 BOND BASIS": ql.Thirty360(ql.Thirty360.BondBasis)}[convention.fixed_day_count]
    overnight = isinstance(convention, OvernightSwaptionConvention)
    args = [
        expiry_coordinate, term_coordinate,
        ql.QuoteHandle(ql.SimpleQuote(source_vol)), index, ql.Period(convention.fixed_frequency),
        fixed_dc, index.dayCounter(), ql.YieldTermStructureHandle(discount),
        ql.BlackCalibrationHelper.PriceError, ql.nullDouble(), 1.0,
        ql.Normal if source_type == "Normal" else ql.ShiftedLognormal, shift,
    ]
    if overnight:
        # The Python QL wheel's O/N SwaptionHelper ignores the explicit
        # settlement lag; native ORE uses a fork that applies it. Independently
        # construct the actual OIS from the source lag and expiry instead.
        assert settlement_days is not None
        calendar = index.fixingCalendar()
        bdc = index.businessDayConvention()
        expiry = ql.Date.from_date(instrument.quote.expiry)
        start = calendar.advance(expiry, settlement_days, ql.Days, bdc)
        end = (calendar.adjust(term_coordinate, bdc)
               if isinstance(term_coordinate, ql.Date)
               else calendar.advance(start, term_coordinate, bdc))
        schedule = ql.Schedule(start, end, ql.Period(convention.fixed_frequency),
                               calendar, bdc, bdc, ql.DateGeneration.Forward, False)
        averaging = (ql.RateAveraging.Simple if convention.averaging_method == "simple_telescopic"
                     else ql.RateAveraging.Compound)
        swap = ql.OvernightIndexedSwap(
            ql.Swap.Receiver, [1.], schedule, instrument.forward, fixed_dc,
            [1.], schedule, index, 0., 0, ql.Following, ql.NullCalendar(), True, averaging,
        )
        swap.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(discount)))
        option = ql.Swaption(swap, ql.EuropeanExercise(expiry))
        handle = ql.QuoteHandle(ql.SimpleQuote(source_vol))
        if source_type == "Normal":
            option.setPricingEngine(ql.BachelierSwaptionEngine(
                ql.YieldTermStructureHandle(discount), handle, ql.Actual365Fixed()))
        else:
            option.setPricingEngine(ql.BlackSwaptionEngine(
                ql.YieldTermStructureHandle(discount), handle, ql.Actual365Fixed(), shift))
        market_price = option.NPV()
    else:
        helper = ql.SwaptionHelper(*args)
        swap = helper.swaption().underlying()
        market_price = helper.marketValue()
    assert swap.startDate().to_date() == instrument.quote.swap_start
    assert swap.maturityDate().to_date() == instrument.quote.swap_end
    assert market_price == pytest.approx(instrument.target_price, abs=2e-12, rel=0)
    fixed = tuple(swap.fixedLeg())
    floating = tuple(swap.floatingLeg())
    assert len(fixed) == len(instrument.schedule.payment_dates)
    assert len(floating) == len(instrument.floating_schedule)
    for native_flow, start, end, payment, accrual in zip(
            fixed, instrument.schedule.accrual_starts, instrument.schedule.accrual_ends,
            instrument.schedule.payment_dates, instrument.schedule.accrual_fractions, strict=True):
        coupon = ql.as_coupon(native_flow)
        assert (coupon.accrualStartDate().to_date(), coupon.accrualEndDate().to_date(),
                coupon.date().to_date()) == (start, end, payment)
        assert coupon.accrualPeriod() == pytest.approx(accrual, abs=1e-14, rel=0)
        assert coupon.amount() == pytest.approx(instrument.forward*accrual, abs=2e-12, rel=0)
    for native_flow, local in zip(floating, instrument.floating_schedule, strict=True):
        coupon = ql.as_floating_rate_coupon(native_flow)
        assert (coupon.accrualStartDate().to_date(), coupon.accrualEndDate().to_date(),
                coupon.date().to_date()) == (local.accrual_start, local.accrual_end, local.payment_date)
        assert coupon.accrualPeriod() == pytest.approx(local.coupon_accrual, abs=1e-14, rel=0)
        if overnight:
            native_on = ql.as_overnight_indexed_coupon(native_flow)
            assert native_on.fixingDates()[0].to_date() == local.fixing_date
            assert native_on.valueDates()[0].to_date() == local.value_date
            assert native_on.valueDates()[-1].to_date() == local.projection_maturity_date
        else:
            assert coupon.fixingDate().to_date() == local.fixing_date
            value = index.valueDate(coupon.fixingDate())
            assert value.to_date() == local.value_date
            assert index.maturityDate(value).to_date() == local.index_maturity_date
        assert coupon.amount() == pytest.approx(projected_coupon_amount(local, projection_view),
                                                abs=2e-12, rel=0)
    return len(fixed), len(floating)


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh native mixed-surface comparison is opt-in")
def test_native_mixed_quote_types_and_helper_conventions(tmp_path):
    """One source market with heterogeneous currencies, all four geometry branches,
    distinct quote types, annual vs semiannual/30-360/A365, compound and averaged
    O/N, and explicit tagged displacement quotes for CHF.
    """
    from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
        build_exposure_ccs_ir_calibration_inputs, fit_exposure_ccs_ir_basket,
    )
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.ore_market_selection import resolve_market_roles
    from ingot.calibration.lgm.types import OvernightSwaptionConvention

    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ore"))).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    original = NATIVE_ROOT / "Examples"
    candidate = tmp_path / "candidate/Examples"
    native = tmp_path / "native/Examples"
    shutil.copytree(original / "Input", candidate / "Input")
    shutil.copytree(original / "Exposure/Input", candidate / "Exposure/Input")
    case = candidate / "Exposure/Input"
    simulation = case / "simulation_ccs.xml"
    tree = ET.parse(simulation)
    tree.find(".//Samples").text = "4"
    # Four different date/period coordinate branches, including off-cycle
    # final dates and a date needing a business-day adjustment.
    basket = tree.find(".//InterestRateModels/LGM[@ccy='EUR']/CalibrationSwaptions")
    expiries = [item.strip() for item in basket.findtext("Expiries").split(",")]
    terms = [item.strip() for item in basket.findtext("Terms").split(",")]
    expiries[1], terms[2], expiries[3], terms[3] = (
        "2018-02-05", "2036-08-23", "2022-02-07", "2036-08-23")
    basket.find("Expiries").text = ", ".join(expiries)
    basket.find("Terms").text = ", ".join(terms)
    tree.write(simulation, encoding="utf-8", xml_declaration=True)

    conventions = candidate / "Input/conventions.xml"
    conv = ET.parse(conventions)
    for node in conv.findall("SwapIndex"):
        name = node.findtext("Id")
        if name in {"USD-CMS-1Y", "USD-CMS-30Y"}:
            node.find("Conventions").text = "USD-AVERAGE-OIS-CONVENTIONS"
        elif name in {"GBP-CMS-1Y", "GBP-CMS-30Y"}:
            node.find("Conventions").text = "GBP-OIS-CONVENTIONS"
    conv.write(conventions, encoding="utf-8", xml_declaration=True)

    configuration = candidate / "Input/curveconfig.xml"
    tree = ET.parse(configuration)
    node = next(node for node in tree.findall("./SwaptionVolatilities/SwaptionVolatility")
                if node.findtext("CurveId") == "CHF_SW_N")
    node.find("VolatilityType").text = "ShiftedLognormal"
    node.find("DayCounter").text = "A360"
    option_tenors = tuple(x.strip() for x in node.findtext("OptionTenors").split(","))
    swap_tenors = tuple(x.strip() for x in node.findtext("SwapTenors").split(","))
    ET.SubElement(node, "QuoteTag").text = "TESTSHIFT"
    tree.write(configuration, encoding="utf-8", xml_declaration=True)
    market = candidate / "Input/market_20160205.txt"
    # Native ORE displacement quote is per swap tenor, never per option expiry.
    # Preserve untagged normal quotes as decoys.
    with market.open("a") as stream:
        for i, expiry in enumerate(option_tenors):
            for j, term in enumerate(swap_tenors):
                vol = .12 + .0001*i + .0001*j
                stream.write(f"\n20160205 SWAPTION/RATE_SLNVOL/CHF/TESTSHIFT/{expiry}/{term}/ATM {vol:.10f}")
        for j, term in enumerate(swap_tenors):
            stream.write(f"\n20160205 SWAPTION/SHIFT/CHF/TESTSHIFT/{term} {.04+.00005*j:.10f}")
        stream.write("\n")

    entry = case / "ore_ccs.xml"
    tree = ET.parse(entry)
    tree.find("./Setup/Parameter[@name='logMask']").text = "255"
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    shutil.copytree(candidate, native)
    subprocess.run([str(executable), "Input/ore_ccs.xml"], cwd=native / "Exposure",
                   timeout=180, capture_output=True, text=True, check=True)
    assert not (candidate / "Exposure/Output").exists()
    log = (native / "Exposure/Output/ccs/log.txt").read_text().splitlines()

    assembly = assemble_exposure_market(entry)
    role = resolve_market_roles(ET.fromstring(entry.read_bytes()),
                                assembly.source_files["marketConfigFile"])["lgmcalibration"]
    selected = assembly.ccs_calibration_market
    inputs = build_exposure_ccs_ir_calibration_inputs(
        market=selected, role=role, source_files=assembly.source_files,
    )
    from ingot.adapters.market_inputs.exposure_ccs_ir_geometry import resolve_helper_coordinates
    from ingot.calibration.swaption_targets import surface_target_shift
    from ingot.market_builders.helper_ql_state import source_curve_ql_state

    source_types = {}
    coupon_counts = [0, 0]
    for currency in ("EUR", "USD", "GBP", "CHF", "JPY"):
        factor = f"IR:{currency}"
        bound = inputs.baskets[factor]
        surface = selected.swaption_surfaces[bound.request.surface.object_reference]
        source_types[currency] = surface.quote_type
        fit = fit_exposure_ccs_ir_basket(bound)
        start = next(i for i, line in enumerate(log) if f": LGM {currency} calibration errors:" in line)
        count = len(bound.instruments)
        native_basket = _native_rows(log[start:], ": Basket details:", count)
        native_fit = _native_rows(log[start:], ": Calibration details (with time grid = calibration swaption expiries):", count)
        if currency in {"USD", "GBP"}:
            expected = "simple_telescopic" if currency == "USD" else "compound"
            assert all(isinstance(inst.convention, OvernightSwaptionConvention)
                       and inst.convention.averaging_method == expected
                       for inst in bound.instruments)
        if currency == "CHF":
            assert len(surface.shift_quote_keys) == len(swap_tenors)
            assert surface.shift_quote_values[0] == pytest.approx(.04)
            assert all("TESTSHIFT" in key for key in surface.shift_quote_keys)
        for target, projection_ref, instrument, alpha, source_vol, row, calibration in zip(
                bound.request.targets, bound.projection_curve_references,
                bound.instruments, fit.alpha_values,
                selected.target_surface_volatilities[factor], native_basket, native_fit,
                strict=True):
            # Native diagnostic prints only six significant digits.
            assert _six_digits(instrument.forward) == float(row[4])
            assert _six_digits(instrument.annuity) == float(row[5])
            assert _six_digits(source_vol) == float(calibration[3])
            assert _six_digits(instrument.target_price) == float(calibration[6])
            assert _six_digits(alpha) == float(calibration[8])
            assert _six_digits(instrument.expiry_time) == float(calibration[1])
            with source_curve_ql_state(instrument.asof, at_par_coupons=True):
                geometry = resolve_helper_coordinates(target, surface, conv.getroot(), instrument.asof)
                term = target.term.date if geometry.dated_term else target.term.source
                shift = surface_target_shift(surface.surface, geometry, term=term)
                from ingot.adapters.model_inputs.calibration_request_types import CalibrationDateSpec
                expiry_coordinate = (
                    ql.Date.from_date(instrument.quote.expiry)
                    if isinstance(target.expiry, CalibrationDateSpec) or geometry.dated_term
                    else ql.Period(target.expiry.source)
                )
                term_coordinate = (
                    ql.Date.from_date(target.term.date) if geometry.dated_term
                    else ql.Period(target.term.source)
                )
                count_fixed, count_floating = _check_mixed_helper_cashflows(
                    instrument=instrument, source_vol=source_vol,
                    expiry_coordinate=expiry_coordinate, term_coordinate=term_coordinate,
                    source_type=surface.quote_type, shift=shift,
                    discount=selected.curve_objects[bound.discount_curve_reference],
                    projection=selected.curve_objects[projection_ref],
                    projection_view=bound.projection_curves[instrument.projection_curve_digest],
                    settlement_days=geometry.terms.settlement_days,
                )
                coupon_counts[0] += count_fixed
                coupon_counts[1] += count_floating
        max_residual = max(abs(value) for value in fit.price_residuals)
        assert max_residual < 1e-8
        print(f"{currency}: {count} helpers, {surface.quote_type}, max price residual={max_residual:.3g}")
    print(f"Independent QL coupon checks: {coupon_counts[0]} fixed / {coupon_counts[1]} floating")
    assert source_types == {
        "EUR": "Normal", "JPY": "ShiftedLognormal", "CHF": "ShiftedLognormal",
        "USD": "Lognormal", "GBP": "Lognormal",
    }
