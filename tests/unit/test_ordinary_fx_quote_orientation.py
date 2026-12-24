from __future__ import annotations

from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import _ore_dominant_fx_source


FIXTURE = Path(__file__).parents[1] / "fixtures/fx_gbp_usd/Input"
DIRECT = "20160205 FX/RATE/GBP/USD 1.40\n"
INVERSE = "20160205 FX/RATE/USD/GBP 0.7092198581560284\n"


def _case(tmp_path: Path, *, direct: bool, inverse: bool, order: tuple[str, ...] = ()) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    input_dir = tmp_path / "Input"
    shutil.copytree(FIXTURE, input_dir)
    original = input_dir / "market_20160205_flat.txt"
    rows = [line for line in original.read_text(encoding="utf-8").splitlines()
            if "FX/RATE/GBP/USD" not in line and "FX/RATE/USD/GBP" not in line]
    if order:
        original.rename(input_dir / "market_base.txt")
        (input_dir / "market_base.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (input_dir / "direct.txt").write_text(DIRECT if direct else "", encoding="utf-8")
        (input_dir / "inverse.txt").write_text(INVERSE if inverse else "", encoding="utf-8")
        tree = ET.parse(input_dir / "ore.xml")
        setup = tree.getroot().find("./Setup")
        assert setup is not None
        setup.find("./Parameter[@name='marketDataFile']").text = "market_base.txt," + ",".join(order)
        tree.write(input_dir / "ore.xml", encoding="utf-8", xml_declaration=True)
    else:
        if direct:
            rows.append(DIRECT.strip())
        if inverse:
            rows.append(INVERSE.strip())
        original.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return input_dir / "ore.xml"


def _reverse_gbp_usd_role(ore: Path) -> None:
    market = ore.parent / "todaysmarket.xml"
    tree = ET.parse(market)
    spots = tree.getroot().find("./FxSpots[@id='default']")
    assert spots is not None
    for node in list(spots):
        if node.attrib.get("pair") == "GBPUSD":
            spots.remove(node)
    ET.SubElement(spots, "FxSpot", pair="USDGBP").text = "FX/USD/GBP"
    tree.write(market, encoding="utf-8", xml_declaration=True)


def test_ordinary_fx_prefers_direct_quote_in_either_file_order(tmp_path):
    for order in (("direct.txt", "inverse.txt"), ("inverse.txt", "direct.txt")):
        ore = _case(tmp_path / str(len(list(tmp_path.iterdir()))), direct=True,
                    inverse=True, order=order)
        request = read_request(ore)
        snapshot = load_market_snapshot(request, allow_inverse_fx_spots=True)
        assert snapshot.fx_spots[("GBP", "USD")] == 1.4
        assert snapshot.fx_spot_source_keys[("GBP", "USD")] == "FX/RATE/GBP/USD"
        market = build_source_bound_market(request, snapshot, allow_inverse_fx_spots=True)
        assert market is not None
        assert market.provenance["fx-spot:GBP/USD"]["source_quote_id"] == "FX/RATE/GBP/USD"


def test_inverse_only_is_ordinary_opt_in_and_records_actual_source_key(tmp_path):
    ore = _case(tmp_path, direct=False, inverse=True)
    request = read_request(ore)
    with pytest.raises(ValueError, match="missing raw FX spot quote"):
        load_market_snapshot(request)
    snapshot = load_market_snapshot(request, allow_inverse_fx_spots=True)
    assert snapshot.fx_spots[("GBP", "USD")] == pytest.approx(1.41)
    assert snapshot.fx_spot_source_keys[("GBP", "USD")] == "FX/RATE/USD/GBP"
    market = build_source_bound_market(request, snapshot, allow_inverse_fx_spots=True)
    assert market is not None
    assert market.provenance["fx-spot:GBP/USD"]["source_quote_id"] == "FX/RATE/USD/GBP"
    assert market.provenance["fx-spot:GBP/USD"]["inverted"] is True


@pytest.mark.parametrize("order", [("direct.txt", "inverse.txt"), ("inverse.txt", "direct.txt")])
def test_reversed_configured_role_uses_ore_dominant_raw_orientation(tmp_path, order):
    ore = _case(tmp_path, direct=True, inverse=True, order=order)
    _reverse_gbp_usd_role(ore)
    request = read_request(ore)
    snapshot = load_market_snapshot(request, allow_inverse_fx_spots=True)
    # ORE's GBP/USD dominance survives even though the selected role asks USD/GBP.
    assert snapshot.fx_spots[("USD", "GBP")] == pytest.approx(1.0 / 1.4)
    assert snapshot.fx_spot_source_keys[("USD", "GBP")] == "FX/RATE/GBP/USD"
    market = build_source_bound_market(request, snapshot, allow_inverse_fx_spots=True)
    assert market is not None
    assert market.provenance["fx-spot:USD/GBP"]["source_quote_id"] == "FX/RATE/GBP/USD"
    assert market.provenance["fx-spot:USD/GBP"]["inverted"] is True


def test_reversed_configured_role_reciprocates_dominant_source_not_role_quote(tmp_path):
    ore = _case(tmp_path, direct=True, inverse=True)
    _reverse_gbp_usd_role(ore)
    snapshot = load_market_snapshot(read_request(ore), allow_inverse_fx_spots=True)
    assert snapshot.fx_spots[("USD", "GBP")] != pytest.approx(0.7092198581560284)
    assert snapshot.fx_spots[("USD", "GBP")] == pytest.approx(0.7142857142857143)


def test_unknown_dual_orientation_has_no_implicit_ordering():
    assert _ore_dominant_fx_source("AAA", "BBB") == ""


def test_reversed_role_rejects_invalid_dominant_quote_even_if_other_side_is_valid(tmp_path):
    ore = _case(tmp_path, direct=False, inverse=True)
    _reverse_gbp_usd_role(ore)
    data = ore.parent / "market_20160205_flat.txt"
    data.write_text(data.read_text(encoding="utf-8") + f"20160205 FX/RATE/GBP/USD nan\n")
    with pytest.raises(ValueError, match="non-finite market quote|must be positive and finite"):
        load_market_snapshot(read_request(ore), allow_inverse_fx_spots=True)


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf"])
def test_invalid_present_direct_quote_does_not_fall_back_to_inverse(tmp_path, bad):
    ore = _case(tmp_path, direct=False, inverse=True)
    data = ore.parent / "market_20160205_flat.txt"
    data.write_text(data.read_text(encoding="utf-8") +
                    f"20160205 FX/RATE/GBP/USD {bad}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="(FX spot .* must be positive and finite|non-finite market quote)"):
        load_market_snapshot(read_request(ore), allow_inverse_fx_spots=True)
