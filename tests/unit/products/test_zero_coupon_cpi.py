from __future__ import annotations

from shutil import copy2, copytree
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.product_inputs.ore_zero_coupon_cpi import read_ore_zero_coupon_cpi_trades
from ingot.adapters.report_inputs.market_risk_zero_coupon_cpi import (
    is_zero_coupon_cpi_swap, price_market_risk_ordinary_zero_coupon_cpi,
)
from ingot.adapters.report_inputs.market_risk_ordinary_partitions import price_ordinary_partitions
from ingot.adapters.original_cli_reports import select_original_cli_capability
from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability
from ingot.errors import UnsupportedInputError


CASE = Path(__file__).resolve().parents[2] / "fixtures/zero_coupon_cpi/Examples"


def _entrypoint(tmp_path: Path, fixing_file: str) -> Path:
    root_dir = tmp_path / "Examples"
    source_input = CASE / "Exposure/Input"
    target_input = root_dir / "Exposure/Input"
    copytree(source_input, target_input)
    (root_dir / "Input").mkdir(parents=True)
    copy2(CASE / "Input/pricingengine.xml", root_dir / "Input/pricingengine.xml")
    entry = target_input / "ore_ingot_cpi_only_npv_cashflow.xml"
    root = ET.parse(entry)
    root.find("./Setup/Parameter[@name='fixingDataFile']").text = fixing_file
    result = target_input / "selected.xml"
    root.write(result, encoding="utf-8", xml_declaration=True)
    return result


def test_zero_coupon_cpi_contract_consumes_native_conventions_and_signs():
    portfolio = CASE / "Exposure/Input/portfolio_euhicpxt_cpi_only.xml"
    root = ET.parse(portfolio).getroot()
    assert is_zero_coupon_cpi_swap(root.find("./Trade"))
    contract = read_ore_zero_coupon_cpi_trades(
        portfolio.read_bytes(), trade_ids=("trade_02",))[0]
    assert contract.fixed_compounding == "Compounded"
    assert contract.fixed_years == 20
    assert contract.fixed_payer is True
    assert contract.cpi_payer is False
    assert contract.fixed_accrual_start.isoformat() == "2020-11-04"
    assert contract.fixed_accrual_end.isoformat() == "2040-11-05"
    assert contract.fixed_payment_date.isoformat() == "2040-11-05"
    assert contract.cpi_payment_date == contract.fixed_payment_date
    assert contract.observation_lag == "3M"
    assert contract.interpolation == "AsIndex"


def test_zero_coupon_cpi_native_present_altered_and_unrelated_fixing_controls(tmp_path):
    present = price_market_risk_ordinary_zero_coupon_cpi(
        _entrypoint(tmp_path / "present", "fixings_inflation.txt"),
        trade_ids=("trade_02",))
    altered = price_market_risk_ordinary_zero_coupon_cpi(
        _entrypoint(tmp_path / "altered", "fixings_euhicpxt_altered.txt"),
        trade_ids=("trade_02",))
    unrelated = price_market_risk_ordinary_zero_coupon_cpi(
        _entrypoint(tmp_path / "unrelated", "fixings_unused.txt"),
        trade_ids=("trade_02",))
    assert present.npv[0].npv_local == pytest.approx(0.0, abs=1e-6)
    assert present.npv[0].maturity.isoformat() == "2040-11-05"
    assert present.cashflows[0].amount == pytest.approx(-12616174.3237, abs=3e-5)
    assert present.cashflows[0].discount_factor == pytest.approx(1.00832242, abs=1e-10)
    assert present.cashflows[1].amount == pytest.approx(12616174.3237, abs=3e-5)
    assert present.cashflows[1].fixing_date.isoformat() == "2040-08-05"
    assert present.cashflows[1].fixing_value == pytest.approx(132.3436686558, abs=1e-9)
    assert altered.npv[0].npv_local == pytest.approx(121269.508348, abs=1e-6)
    assert altered.cashflows[1].amount == pytest.approx(12736442.9064, abs=3e-5)
    assert unrelated.npv[0].npv_local == pytest.approx(present.npv[0].npv_local, abs=1e-12)
    assert unrelated.cashflows == present.cashflows


def test_zero_coupon_cpi_missing_base_fixing_is_explicit_and_yields_no_rows(tmp_path):
    source = _entrypoint(tmp_path / "missing", "fixings_euhicpxt_omitted.txt")
    with pytest.raises((ValueError, UnsupportedInputError), match="historical CPI.*base-month fixing"):
        price_market_risk_ordinary_zero_coupon_cpi(source, trade_ids=("trade_02",))


def test_ordinary_partition_dispatches_zero_coupon_without_entering_coupon_adapter(tmp_path):
    source = _entrypoint(tmp_path / "routed", "fixings_inflation.txt").resolve()
    root = ET.parse(source).getroot()
    scope = SimpleNamespace(request=SimpleNamespace(input_dir=source.parent))
    audit = SimpleNamespace(portfolio_trade_types=(("trade_02", "Swap"),))
    excluded = {"trade_02": "ordinary source valuation unavailable"}
    npvs, flows = price_ordinary_partitions(source, root, scope, audit, excluded)
    assert len(npvs) == 1
    assert len(flows) == 2
    assert npvs[0].trade_id == "trade_02"
    assert [row.flow_type for row in flows] == ["Interest", "Index"]


def test_ordinary_partition_missing_fixing_keeps_trade_excluded_without_zero_rows(tmp_path):
    source = _entrypoint(tmp_path / "missing-route", "fixings_euhicpxt_omitted.txt").resolve()
    root = ET.parse(source).getroot()
    scope = SimpleNamespace(request=SimpleNamespace(input_dir=source.parent))
    audit = SimpleNamespace(portfolio_trade_types=(("trade_02", "Swap"),))
    excluded = {"trade_02": "ordinary source valuation unavailable"}
    npvs, flows = price_ordinary_partitions(source, root, scope, audit, excluded)
    assert npvs == []
    assert flows == []
    assert "historical CPI" in excluded["trade_02"]


def test_public_cli_capability_is_scoped_to_npv_cashflow_only_and_fails_missing_fixing(tmp_path):
    present = _entrypoint(tmp_path / "cli-present", "fixings_inflation.txt").resolve()
    assert select_original_cli_capability(present) == "zero_coupon_cpi_deterministic"
    dispatch = dispatch_ore_capability(present)
    assert dispatch.status is EngineCapabilityStatus.RESOLVED
    assert dispatch.capability == "original_cli_reports"
    assert dispatch.prepared_result.complete is True
    assert set(dispatch.prepared_result.reports) == {"npv.csv", "flows.csv"}

    missing = _entrypoint(tmp_path / "cli-missing", "fixings_euhicpxt_omitted.txt").resolve()
    failed = dispatch_ore_capability(missing)
    assert failed.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert failed.capability == "zero_coupon_cpi_deterministic"
    assert "historical CPI" in failed.error


def test_zero_coupon_cpi_setup_input_path_wins_over_entrypoint_decoy(tmp_path):
    source = _entrypoint(tmp_path, "fixings_inflation.txt").resolve()
    selected = source.parent.parent / "Selected"
    copytree(source.parent, selected)
    # The same-named file beside ore.xml has the original value, while
    # Setup.inputPath selects the altered fixing; don't read the decoy.
    copy2(selected / "fixings_euhicpxt_altered.txt", selected / "fixings_inflation.txt")
    tree = ET.parse(source)
    tree.find("./Setup/Parameter[@name='inputPath']").text = "Selected"
    tree.write(source)
    assert select_original_cli_capability(source) == "zero_coupon_cpi_deterministic"
    result = price_market_risk_ordinary_zero_coupon_cpi(source, trade_ids=("trade_02",))
    assert result.npv[0].npv_local == pytest.approx(121269.508348, abs=1e-6)


def test_zero_coupon_cpi_source_mutation_during_calibration_is_rejected(tmp_path, monkeypatch):
    from ingot.adapters.market_inputs import ore_zero_coupon_cpi

    source = _entrypoint(tmp_path, "fixings_inflation.txt").resolve()
    original = ore_zero_coupon_cpi.calibrate_ore_inflation_curve

    def mutate_after_calibration(**kwargs):
        result = original(**kwargs)
        path = kwargs["market_file"]
        path.write_bytes(path.read_bytes() + b"\n# changed after selection\n")
        return result

    monkeypatch.setattr(ore_zero_coupon_cpi, "calibrate_ore_inflation_curve", mutate_after_calibration)
    with pytest.raises(UnsupportedInputError, match="source inputs changed"):
        price_market_risk_ordinary_zero_coupon_cpi(source, trade_ids=("trade_02",))


@pytest.mark.parametrize("edit", ["reverse", "extra", "duplicate"])
def test_zero_coupon_cpi_rejects_unrepresented_source_shape(edit):
    portfolio = CASE / "Exposure/Input/portfolio_euhicpxt_cpi_only.xml"
    tree = ET.parse(portfolio)
    root = tree.getroot()
    swap = root.find("./Trade/SwapData")
    if edit == "reverse":
        leg = swap[0]
        swap.remove(leg)
        swap.append(leg)
    elif edit == "extra":
        ET.SubElement(swap, "UnsupportedField")
    else:
        root.append(ET.fromstring(ET.tostring(root.find("Trade"))))
    with pytest.raises(UnsupportedInputError):
        read_ore_zero_coupon_cpi_trades(ET.tostring(root), trade_ids=("trade_02",))


def test_zero_coupon_cpi_refuses_unknown_source_control_before_publish(tmp_path):
    source = _entrypoint(tmp_path, "fixings_inflation.txt")
    tree = ET.parse(source)
    ET.SubElement(tree.find("Setup"), "Parameter", name="includeReferenceDateEvents").text = "true"
    tree.write(source)
    rejected = dispatch_ore_capability(source)
    assert rejected.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert "setup/fixing controls" in rejected.error
