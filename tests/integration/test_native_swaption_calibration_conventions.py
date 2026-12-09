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
