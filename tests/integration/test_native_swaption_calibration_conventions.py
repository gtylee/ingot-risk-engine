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
