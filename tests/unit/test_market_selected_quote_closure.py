"""Only curves in the selected TodayMarket dependency graph require quotes."""
from pathlib import Path
from shutil import copytree
from hashlib import sha256
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.cli import main as cli_main
from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability


FIXTURE = Path(__file__).parents[1] / "fixtures/minimal_eur_swap/Input"


def _copy(tmp_path: Path) -> Path:
    target = tmp_path / "Input"
    copytree(FIXTURE, target)
    return target / "ore.xml"


def _add_curve(file: Path, curve_id: str, quote: str) -> None:
    tree = ET.parse(file)
    parent = tree.getroot().find("YieldCurves")
    curve = ET.SubElement(parent, "YieldCurve")
    ET.SubElement(curve, "CurveId").text = curve_id
    segments = ET.SubElement(curve, "Segments")
    direct = ET.SubElement(segments, "Direct")
    ET.SubElement(ET.SubElement(direct, "Quotes"), "Quote").text = quote
    tree.write(file)


def test_unselected_curve_quote_is_not_validated_or_built(tmp_path):
    original = read_request(FIXTURE / "ore.xml")
    expected = load_market_snapshot(original)
    ore = _copy(tmp_path)
    _add_curve(ore.parent / "curveconfig.xml", "UNUSED", "ZERO/RATE/EUR/UNUSED/A360/99Y")
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    assert snapshot.curve_quotes == expected.curve_quotes
    assert "UNUSED" not in snapshot.curve_quotes
    market = build_source_bound_market(request, snapshot)
    assert set(market.discount_curves) == set(expected.currency_discount_curves)


def test_selected_curve_missing_quote_fails_closed(tmp_path):
    ore = _copy(tmp_path)
    config = ore.parent / "curveconfig.xml"
    tree = ET.parse(config)
    selected = next(node for node in tree.getroot().find("YieldCurves") if node.findtext("CurveId") == "EUR1D")
    ET.SubElement(selected.find("./Segments/Direct/Quotes"), "Quote").text = "ZERO/RATE/EUR/EUR1D/A360/99Y"
    tree.write(config)
    with pytest.raises(ValueError, match="missing raw quote .*99Y.* required by curve EUR1D"):
        load_market_snapshot(read_request(ore))


def test_selected_curve_definition_and_quote_identifier_are_required(tmp_path):
    ore = _copy(tmp_path)
    config = ore.parent / "curveconfig.xml"
    tree = ET.parse(config)
    selected = next(node for node in tree.getroot().find("YieldCurves") if node.findtext("CurveId") == "EUR1D")
    selected.find("CurveId").text = "RENAMED"
    tree.write(config)
    with pytest.raises(UnsupportedInputError, match="selected yield curve definition.*EUR1D"):
        load_market_snapshot(read_request(ore))


def test_direct_zero_convention_rename_preserves_exact_curve(tmp_path):
    original = read_request(FIXTURE / "ore.xml")
    baseline = build_source_bound_market(original, load_market_snapshot(original))
    baseline_value = baseline.discount_curves["EUR"].discount(ql.Date(8, 2, 2017))

    ore = _copy(tmp_path)
    config = ore.parent / "curveconfig.xml"
    config_tree = ET.parse(config)
    eur1d = next(node for node in config_tree.getroot().find("YieldCurves")
                 if node.findtext("CurveId") == "EUR1D")
    eur1d.find("./Segments/Direct/Conventions").text = "RENAMED-EUR-ZERO"
    config_tree.write(config)
    conventions = ore.parent / "conventions.xml"
    convention_tree = ET.parse(conventions)
    zero = next(node for node in convention_tree.getroot().findall("Zero")
                if node.findtext("Id") == "EUR-ZERO-CONVENTIONS-TENOR-BASED")
    renamed = ET.fromstring(ET.tostring(zero))
    renamed.find("Id").text = "RENAMED-EUR-ZERO"
    convention_tree.getroot().append(renamed)
    convention_tree.write(conventions)

    request = read_request(ore)
    renamed = build_source_bound_market(request, load_market_snapshot(request))
    assert renamed.discount_curves["EUR"].discount(ql.Date(8, 2, 2017)) == pytest.approx(
        baseline_value, abs=1e-15, rel=0.0)


def test_selected_direct_zero_missing_convention_fails_closed(tmp_path):
    ore = _copy(tmp_path)
    config = ore.parent / "curveconfig.xml"
    tree = ET.parse(config)
    eur1d = next(node for node in tree.getroot().find("YieldCurves")
                 if node.findtext("CurveId") == "EUR1D")
    eur1d.find("./Segments/Direct/Conventions").text = "NO-SUCH-ZERO-CONVENTION"
    tree.write(config)
    with pytest.raises(UnsupportedInputError, match="zero convention reference.*missing or duplicated"):
        load_market_snapshot(read_request(ore))


def test_direct_zero_extrapolation_flag_is_respected(tmp_path):
    ore = _copy(tmp_path)
    config = ore.parent / "curveconfig.xml"
    tree = ET.parse(config)
    eur1d = next(node for node in tree.getroot().find("YieldCurves")
                 if node.findtext("CurveId") == "EUR1D")
    ET.SubElement(eur1d, "Extrapolation").text = "false"
    tree.write(config)
    request = read_request(ore)
    market = build_source_bound_market(request, load_market_snapshot(request))
    with pytest.raises(RuntimeError):
        market.discount_curves["EUR"].discount(ql.Date(10, 2, 2017))


def test_selected_curve_currency_must_match_full_yield_reference(tmp_path):
    ore = _copy(tmp_path)
    config = ore.parent / "curveconfig.xml"
    tree = ET.parse(config)
    eur1d = next(node for node in tree.getroot().find("YieldCurves")
                 if node.findtext("CurveId") == "EUR1D")
    eur1d.find("Currency").text = "USD"
    tree.write(config)
    with pytest.raises(UnsupportedInputError, match="selected discount reference for EUR resolves to curve EUR1D configured for USD"):
        load_market_snapshot(read_request(ore))


def test_wrong_fx_object_reference_is_rejected_instead_of_inferred(tmp_path):
    ore = _copy(tmp_path)
    market_config = ore.parent / "todaysmarket.xml"
    tree = ET.parse(market_config)
    fx = tree.getroot().find("./FxSpots/FxSpot")
    fx.text = "FX/EUR/USD"
    tree.write(market_config)
    with pytest.raises(UnsupportedInputError, match="invalid FX spot mapping"):
        load_market_snapshot(read_request(ore))


def test_missing_selected_fx_quote_is_rejected(tmp_path):
    source = Path(__file__).parents[1] / "fixtures/fx_gbp_usd/Input"
    case_root = tmp_path / "FX"
    target = case_root / "Input"
    copytree(source, target)
    ore = target / "ore.xml"
    market_data = target / "market_20160205_flat.txt"
    rows = [row for row in market_data.read_text().splitlines()
            if "FX/RATE/EUR/USD" not in row]
    market_data.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing raw FX spot quote.*FX/RATE/EUR/USD"):
        load_market_snapshot(read_request(ore))


def test_snapshot_rejects_raw_quote_mutation_before_curve_build(tmp_path):
    ore = _copy(tmp_path)
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    market_data = ore.parent / "market_20160205_flat.txt"
    market_data.write_text(market_data.read_text().replace(
        "ZERO/RATE/EUR/EUR1D/A360/1Y 0.020",
        "ZERO/RATE/EUR/EUR1D/A360/1Y 0.025"), encoding="utf-8")
    with pytest.raises(UnsupportedInputError, match="market snapshot differs from the currently selected"):
        build_source_bound_market(request, snapshot)


def test_configured_fixing_source_is_resolved_hashed_and_mutation_bound(tmp_path):
    ore = _copy(tmp_path)
    request = read_request(ore)
    fixing_file = ore.parent / "fixings_20160205.txt"
    assert request.fixing_data_file == fixing_file.resolve()

    initial_bytes = fixing_file.read_bytes()
    initial_snapshot = load_market_snapshot(request)
    initial_digest = sha256(initial_bytes).hexdigest()
    assert initial_snapshot.source_sha256["fixing_data_file"] == initial_digest
    built_market = build_source_bound_market(request, initial_snapshot)
    assert built_market.provenance["discount:EUR"]["source_sha256"]["fixing_data_file"] == initial_digest

    fixing_file.write_bytes(initial_bytes + b"20160129 EUR-EURIBOR-6M 0.020866\n")
    with pytest.raises(UnsupportedInputError, match="fixing source changed after request binding"):
        load_market_snapshot(request)
    renewed_request = read_request(ore)
    changed_snapshot = load_market_snapshot(renewed_request)
    assert changed_snapshot.source_sha256["fixing_data_file"] == sha256(fixing_file.read_bytes()).hexdigest()
    assert changed_snapshot.source_sha256["fixing_data_file"] != initial_snapshot.source_sha256["fixing_data_file"]
    with pytest.raises(UnsupportedInputError, match="market snapshot differs from the currently selected"):
        build_source_bound_market(renewed_request, initial_snapshot)


def test_omitted_fixing_file_runs_without_a_source_or_fallback(tmp_path, capsys):
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    baseline_ore = _copy(baseline_dir)
    assert dispatch_ore_capability(baseline_ore).status is EngineCapabilityStatus.NOT_APPLICABLE
    assert cli_main([str(baseline_ore)]) == 0
    baseline_output = baseline_ore.parents[1] / "Output"
    expected_reports = {name: (baseline_output / name).read_bytes()
                        for name in ("npv.csv", "flows.csv")}

    case_dir = tmp_path / "omitted"
    case_dir.mkdir()
    ore = _copy(case_dir)
    tree = ET.parse(ore)
    setup = tree.getroot().find("Setup")
    setup.remove(next(node for node in setup.findall("Parameter")
                     if node.get("name") == "fixingDataFile"))
    tree.write(ore)

    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    assert request.fixing_data_file is None
    assert dict(snapshot.fixings) == {}
    assert "fixing_data_file" not in snapshot.source_sha256
    assert cli_main([str(ore)]) == 0
    assert "Priced 1 trade(s)" in capsys.readouterr().out
    output = ore.parents[1] / "Output"
    assert {name: (output / name).read_bytes() for name in expected_reports} == expected_reports


def test_configured_missing_fixing_rejects_without_fallback_or_reports(tmp_path, capsys):
    ore = _copy(tmp_path)
    tree = ET.parse(ore)
    setup = tree.getroot().find("Setup")
    next(node for node in setup.findall("Parameter")
         if node.get("name") == "fixingDataFile").text = "absent/fixings.txt"
    tree.write(ore)

    request = read_request(ore)
    assert request.fixing_data_file == (ore.parent / "absent/fixings.txt").absolute()
    assert dispatch_ore_capability(ore).status is EngineCapabilityStatus.NOT_APPLICABLE
    with pytest.raises(UnsupportedInputError, match="configured fixing input does not exist"):
        load_market_snapshot(request)
    assert cli_main([str(ore)]) == 255
    captured = capsys.readouterr()
    assert "configured fixing input does not exist" in captured.out
    assert captured.err == ""
    assert not (ore.parents[1] / "Output").exists()


def test_configured_fixing_symlink_survives_path_resolution_and_is_rejected(tmp_path):
    ore = _copy(tmp_path)
    fixing_file = ore.parent / "fixings_20160205.txt"
    target = ore.parent / "fixings_target.txt"
    fixing_file.rename(target)
    fixing_file.symlink_to(target.name)

    request = read_request(ore)
    assert request.fixing_data_file == fixing_file.absolute()
    assert request.fixing_data_file.is_symlink()
    with pytest.raises(UnsupportedInputError, match="regular raw file"):
        load_market_snapshot(request)


def test_alternate_valid_discount_curve_reference_is_accepted(tmp_path):
    ore = _copy(tmp_path)
    market_config = ore.parent / "todaysmarket.xml"
    tree = ET.parse(market_config)
    eur = tree.getroot().find("./DiscountingCurves/DiscountingCurve[@currency='EUR']")
    eur.text = "Yield/EUR/EUR6M"
    tree.write(market_config)
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    market = build_source_bound_market(request, snapshot)
    assert snapshot.currency_discount_curves["EUR"] == "EUR6M"
    assert market.provenance["discount:EUR"]["object_reference"] == "Yield/EUR/EUR6M"
    assert market.discount_curves["EUR"].discount(ql.Date(8, 2, 2017)) > 0


def test_direct_zero_roll_and_end_of_month_follow_selected_convention(tmp_path):
    def max_date(case: str, roll: str, eom: bool):
        folder = tmp_path / case
        folder.mkdir()
        ore = _copy(folder)
        ore_tree = ET.parse(ore)
        setup = ore_tree.getroot().find("Setup")
        next(node for node in setup.findall("Parameter")
             if node.get("name") == "asofDate").text = "2020-01-31"
        ore_tree.write(ore)

        config = ore.parent / "curveconfig.xml"
        config_tree = ET.parse(config)
        eur1d = next(node for node in config_tree.getroot().find("YieldCurves")
                     if node.findtext("CurveId") == "EUR1D")
        ET.SubElement(eur1d.find("./Segments/Direct/Quotes"), "Quote").text = (
            "ZERO/RATE/EUR/EUR1D/A360/1M")
        config_tree.write(config)

        conventions = ore.parent / "conventions.xml"
        convention_tree = ET.parse(conventions)
        zero = next(node for node in convention_tree.getroot().findall("Zero")
                    if node.findtext("Id") == "EUR-ZERO-CONVENTIONS-TENOR-BASED")
        zero.find("SpotLag").text = "0"
        roll_node = zero.find("RollConvention")
        if roll_node is None:
            roll_node = ET.SubElement(zero, "RollConvention")
        roll_node.text = roll
        zero.find("EOM").text = str(eom).lower()
        convention_tree.write(conventions)

        market_data = ore.parent / "market_20160205_flat.txt"
        rows = market_data.read_text().replace("20160205", "20200131").splitlines()
        rows.append("20200131 ZERO/RATE/EUR/EUR1D/A360/1M 0.021")
        market_data.write_text("\n".join(rows) + "\n", encoding="utf-8")
        request = read_request(ore)
        return build_source_bound_market(request, load_market_snapshot(request)).discount_curves["EUR"].dates()[1]

    following = max_date("following", "Following", False)
    preceding = max_date("preceding", "Preceding", False)
    end_of_month = max_date("end-of-month", "Following", True)
    assert (following.year(), following.month(), following.dayOfMonth()) == (2020, 3, 2)
    assert (preceding.year(), preceding.month(), preceding.dayOfMonth()) == (2020, 2, 28)
    assert (end_of_month.year(), end_of_month.month(), end_of_month.dayOfMonth()) == (2020, 2, 28)
