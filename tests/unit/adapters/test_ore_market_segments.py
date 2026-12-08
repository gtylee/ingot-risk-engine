
from tests.fixtures.test_source_roots import NATIVE_ROOT
from datetime import date
from hashlib import sha256
import os
from pathlib import Path

import pytest

from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_segments import (
    build_raw_ore_imm_futures_segment,
    reject_unsupported_ore_basis_segment,
)


ENGINE = Path(os.environ.get("INGOT_PINNED_ORE_ENGINE", NATIVE_ROOT))
SOURCE = ENGINE / "OREData/test/input/yieldcurve/mm_future/before_ibor_start"
ROOT = Path(__file__).resolve().parents[3]
PINNED_HASHES = {
    "curveconfig.xml": "0f737670298697e22d5d5152b0fdfcdc9ea48fb6f2f1d61ac6f6b97914c0b2ad",
    "conventions.xml": "9b9b2bf102a5e0a7102a1bc7710559fb31a1b6e35ea9726149dd15cef13084aa",
    "market.txt": "87df1cf6f83143d7b865813b75cef5463cf23308179b4dc9aa8e004cc3fa0440",
}


@pytest.fixture(scope="module")
def pinned_source():
    if not SOURCE.is_dir():
        pytest.skip("pinned ORE source fixture is unavailable")
    for name, expected in PINNED_HASHES.items():
        assert sha256((SOURCE / name).read_bytes()).hexdigest() == expected
    return SOURCE


def test_pinned_ore_usd_mm_future_segment_and_source_quote_ids(pinned_source):
    result = build_raw_ore_imm_futures_segment(
        pinned_source / "curveconfig.xml", pinned_source / "conventions.xml", pinned_source / "market.txt",
        curve_id="USD-LIBOR-3M", asof=date(2020, 8, 18))
    assert result["index_name"] == "USD-LIBOR-3M"
    assert result["day_counter"] == "A365F"
    assert [row[0] for row in result["diagnostics"]] == [
        f"MM_FUTURE/PRICE/USD/2020-{month}/ED/3M" for month in ("08", "09", "10")]
    assert all(abs(row[2]) <= 1e-10 for row in result["diagnostics"])


def test_ore_two_swap_basis_configuration_fails_closed():
    config = ROOT / "tests/fixtures/fast_validation/pythonore_ported/active_csa_mpor/Input/curveconfig.xml"
    with pytest.raises(UnsupportedInputError, match="TenorBasisSwapHelper"):
        reject_unsupported_ore_basis_segment(config, curve_id="EUR-EURIBOR-6M")


def test_unsupported_ore_future_quote_unit_fails_before_bootstrap(tmp_path, pinned_source):
    config = (pinned_source / "curveconfig.xml").read_text().replace("MM_FUTURE/PRICE", "MM_FUTURE/RATE")
    changed = tmp_path / "curveconfig.xml"
    changed.write_text(config)
    with pytest.raises(UnsupportedInputError, match="quote ID, unit"):
        build_raw_ore_imm_futures_segment(
            changed, pinned_source / "conventions.xml", pinned_source / "market.txt",
            curve_id="USD-LIBOR-3M", asof=date(2020, 8, 18))


@pytest.mark.parametrize("old,new,reason", [
    ("<ProjectionCurve>USD-LIBOR-3M</ProjectionCurve>",
     "<ProjectionCurve>USD-LIBOR-3M</ProjectionCurve><PillarChoice>StartDate</PillarChoice>",
     "PillarChoice"),
    ("<InterpolationMethod>LogLinear</InterpolationMethod>",
     "<InterpolationMethod>LogLinear</InterpolationMethod><InterpolationMethod>LogLinear</InterpolationMethod>",
     "duplicate future curve"),
    ("<Tolerance>0.000000000001</Tolerance>",
     "<Tolerance>0.01</Tolerance>", "bootstrap tolerance"),
    ("<Tolerance>0.000000000001</Tolerance>",
     "<Tolerance>1e-20</Tolerance>", "bootstrap tolerance"),
    ("<Tolerance>0.000000000001</Tolerance>",
     "<Tolerance/>", "bootstrap tolerance"),
])
def test_material_future_options_and_duplicate_curve_fields_fail(tmp_path, pinned_source, old, new, reason):
    changed = tmp_path / "curveconfig.xml"
    text = (pinned_source / "curveconfig.xml").read_text()
    assert old in text
    changed.write_text(text.replace(old, new))
    with pytest.raises(UnsupportedInputError, match=reason):
        build_raw_ore_imm_futures_segment(
            changed, pinned_source / "conventions.xml", pinned_source / "market.txt",
            curve_id="USD-LIBOR-3M", asof=date(2020, 8, 18))


def test_duplicate_future_convention_field_fails(tmp_path, pinned_source):
    changed = tmp_path / "conventions.xml"
    text = (pinned_source / "conventions.xml").read_text()
    changed.write_text(text.replace("<Index>USD-LIBOR-3M</Index>",
                                    "<Index>USD-LIBOR-3M</Index><Index>USD-LIBOR-3M</Index>"))
    with pytest.raises(UnsupportedInputError, match="duplicate Future convention"):
        build_raw_ore_imm_futures_segment(
            pinned_source / "curveconfig.xml", changed, pinned_source / "market.txt",
            curve_id="USD-LIBOR-3M", asof=date(2020, 8, 18))
