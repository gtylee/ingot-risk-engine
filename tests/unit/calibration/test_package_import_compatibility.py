from importlib import import_module


def test_legacy_flat_modules_resolve_to_organized_implementations():
    pairs = (
        ("ingot.calibration.types", "ingot.calibration.lgm.types"),
        ("ingot.calibration.swaption", "ingot.calibration.lgm.swaption"),
        ("ingot.calibration.minimal_setup_fit", "ingot.calibration.minimal_setup.lgm_fit"),
        ("ingot.calibration.minimal_setup_fx_fit", "ingot.calibration.minimal_setup.fx_fit"),
        ("ingot.calibration.minimal_setup_gbp", "ingot.calibration.minimal_setup.gbp"),
        ("ingot.calibration.minimal_setup_joint", "ingot.calibration.minimal_setup.joint"),
        ("ingot.calibration.minimal_setup_ore_prorata", "ingot.calibration.minimal_setup.ore_prorata"),
    )
    for legacy_path, organized_path in pairs:
        assert import_module(legacy_path) is import_module(organized_path)


def test_public_calibration_symbols_retain_legacy_module_identity():
    from ingot.calibration.lgm import calibrate_lgm
    from ingot.calibration.minimal_setup import build_minimal_eur_quote_target
    from ingot.calibration.minimal_setup.joint import calibrate_minimal_setup_joint
    from ingot.calibration.minimal_setup.gbp import build_minimal_gbp_swaption_basket
    from ingot.calibration.lgm.types import SwaptionQuote

    assert calibrate_lgm.__module__ == "ingot.calibration.lgm"
    assert build_minimal_eur_quote_target.__module__ == "ingot.calibration.minimal_setup"
    assert calibrate_minimal_setup_joint.__module__ == "ingot.calibration.minimal_setup_joint"
    assert build_minimal_gbp_swaption_basket.__module__ == "ingot.calibration.minimal_setup_gbp"
    assert SwaptionQuote.__module__ == "ingot.calibration.types"
