from datetime import date
from pathlib import Path

import pytest

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market.curve_segments import (build_raw_ore_imm_futures_segment,
                                         reject_unsupported_ore_basis_segment)


SOURCE = Path("/Users/gordonlee/Documents/Engine/OREData/test/input/yieldcurve/mm_future/before_ibor_start")
ROOT = Path(__file__).resolve().parents[3]


def test_pinned_ore_usd_mm_future_segment_and_source_quote_ids():
    if not SOURCE.is_dir():
        pytest.skip("pinned ORE source fixture is unavailable")
    result = build_raw_ore_imm_futures_segment(
        SOURCE / "curveconfig.xml", SOURCE / "conventions.xml", SOURCE / "market.txt",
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


def test_unsupported_ore_future_quote_unit_fails_before_bootstrap(tmp_path):
    if not SOURCE.is_dir():
        pytest.skip("pinned ORE source fixture is unavailable")
    config = (SOURCE / "curveconfig.xml").read_text().replace("MM_FUTURE/PRICE", "MM_FUTURE/RATE")
    changed = tmp_path / "curveconfig.xml"
    changed.write_text(config)
    with pytest.raises(UnsupportedInputError, match="quote ID, unit"):
        build_raw_ore_imm_futures_segment(
            changed, SOURCE / "conventions.xml", SOURCE / "market.txt",
            curve_id="USD-LIBOR-3M", asof=date(2020, 8, 18))
