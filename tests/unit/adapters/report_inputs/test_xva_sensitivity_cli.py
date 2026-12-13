import numpy as np
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass

from ingot.adapters.report_inputs.xva_sensitivity_cli import (
    _base_valuation, _jacobian_rows, _scenario_factor_name,
    sensitivity_row_exceeds_threshold,
)
from ingot.adapters.report_inputs.xva_sensitivity_report import (
    aligned_volatility_keys, report_shift_size as _report_shift_size,
)
from ingot.market_risk.xva_sensitivity import XvaEntity


def test_classic_xva_jacobian_csv_axes_match_ore_raw_and_par_labels():
    labels = ("raw-a", "raw-b")
    jacobian = np.array([[1.0, 2.0], [3.0, 4.0]])
    inverse = np.linalg.inv(jacobian)

    jacobian_rows, inverse_rows = _jacobian_rows(labels, jacobian, inverse, 0.0)

    assert jacobian_rows == [
        ("raw-a", "raw-a", "1.000000000000"),
        ("raw-b", "raw-a", "2.000000000000"),
        ("raw-a", "raw-b", "3.000000000000"),
        ("raw-b", "raw-b", "4.000000000000"),
    ]
    assert inverse_rows == [
        ("raw-a", "raw-a", "-2.000000000000"),
        ("raw-b", "raw-a", "1.000000000000"),
        ("raw-a", "raw-b", "1.500000000000"),
        ("raw-b", "raw-b", "-0.500000000000"),
    ]


def test_classic_xva_scenario_csv_uses_source_factor_label():
    class Key:
        kind = "DISCOUNT_CURVE"

        @staticmethod
        def coordinate_value(name):
            return "1Y" if name == "pillar" else None

    key = Key()
    shift = type("Shift", (), {
        "key": key,
        "label": type("Label", (), {
            "ore_type": "DiscountCurve", "name": "EUR", "index": 0,
        })(),
    })()

    assert _scenario_factor_name(key, {key: shift}) == "DiscountCurve/EUR/0/1Y"
    assert _scenario_factor_name(None, {key: shift}) == ""


def test_classic_xva_threshold_keeps_gamma_only_report_rows():
    # The native row is reportable when gamma exceeds the output threshold,
    # even when its first-order delta is below it.
    assert sensitivity_row_exceeds_threshold(0.0004, 0.002, 0.001)
    assert not sensitivity_row_exceeds_threshold(0.0004, 0.0008, 0.001)
    assert not sensitivity_row_exceeds_threshold(0.001, None, 0.001)


@dataclass(frozen=True)
class _FactorKey:
    kind: str
    qualifier: str
    coordinates: tuple[tuple[str, str], ...]

    def coordinate_value(self, name):
        return dict(self.coordinates).get(name)


def test_classic_xva_volatility_shift_size_follows_ore_node_alignment(tmp_path):
    swaption = _FactorKey("SWAPTION_VOLATILITY", "EUR", (
        ("expiry", "5Y"), ("term", "5Y"), ("strike", "ATM")))
    fxvol = _FactorKey("FX_VOLATILITY", "EUR/USD", (
        ("expiry", "5Y"), ("strike", "ATM")))
    shifts = (SimpleNamespace(key=swaption), SimpleNamespace(key=fxvol))
    config = tmp_path / "xvasensimarket.xml"
    config.write_text("""<Simulation><Market>
      <SwaptionVolatilities><Simulate>true</Simulate><Currencies>EUR</Currencies>
        <Expiries>5Y</Expiries><Terms>5Y</Terms><SimulateATMOnly>true</SimulateATMOnly>
      </SwaptionVolatilities>
      <FxVolatilities><Simulate>true</Simulate><CurrencyPairs>EURUSD</CurrencyPairs>
        <Expiries>5Y</Expiries></FxVolatilities>
    </Market></Simulation>""")
    assembly = SimpleNamespace(source_files={"xvaSensitivityMarketConfigFile": config},
                               asof=date(2024, 2, 29))
    sensitivity = SimpleNamespace(shifts=shifts)
    aligned = aligned_volatility_keys(assembly, sensitivity)
    assert aligned == {swaption, fxvol}
    assert _report_shift_size(shifts[0], 0.004669, aligned) == 0.004669
    assert _report_shift_size(shifts[1], 0.001308, aligned) == 0.001308

    config.write_text(config.read_text().replace(
        "<Expiries>5Y</Expiries></FxVolatilities>",
        "<Expiries>5Y</Expiries><Surface><Moneyness>-0.25,0.25</Moneyness></Surface></FxVolatilities>"))
    strike_mismatch = aligned_volatility_keys(assembly, sensitivity)
    assert strike_mismatch == {swaption}
    assert _report_shift_size(shifts[1], 0.001308, strike_mismatch) == 0.0

    config.write_text(config.read_text().replace("<Expiries>5Y</Expiries>", "<Expiries>3Y</Expiries>", 1)
                      .replace("<Terms>5Y</Terms>", "<Terms>3Y</Terms>")
                      .replace("<Expiries>5Y</Expiries>", "<Expiries>3Y</Expiries>"))
    mismatched = aligned_volatility_keys(assembly, sensitivity)
    assert not mismatched
    assert _report_shift_size(shifts[0], 0.004669, mismatched) == 0.0
    assert _report_shift_size(shifts[1], 0.001308, mismatched) == 0.0
    assert _report_shift_size(
        SimpleNamespace(key=SimpleNamespace(kind="DISCOUNT_CURVE")), 0.0001,
    ) == 0.0001
    assert _report_shift_size(
        SimpleNamespace(key=SimpleNamespace(kind="FX_SPOT")), 0.008831,
    ) == 0.008831


def test_classic_xva_base_preserves_cva_dva_and_trade_entity_keys():
    source = SimpleNamespace(assembly=SimpleNamespace(entrypoint=Path("ore.xml")))
    assignments = SimpleNamespace(trade_ids=("TradeA",), netting_sets=("NetA",))
    run = SimpleNamespace(
        source=source,
        raw_cube=SimpleNamespace(identity="cube-identity", path_ids=(3, 7), currency="EUR"),
        assignments=assignments,
        adjustments_by_netting_set={
            "NetA": SimpleNamespace(cva=12.5, dva=2.25),
        },
        adjustments_by_trade={
            "TradeA": SimpleNamespace(cva=12.5, dva=2.25),
        },
        funding_by_netting_set={"NetA": dict.fromkeys(
            ("FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP"), 0.0)},
        funding_by_trade={"TradeA": dict.fromkeys(
            ("FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP"), 0.0)},
    )

    valuation = _base_valuation(run, "common-draws")

    assert valuation.draws_id == "common-draws"
    assert valuation.path_ids == (3, 7)
    assert dict(valuation.values) == {
        XvaEntity("NetA"): {
            "CVA": 12.5, "DVA": 2.25, "FBA": 0.0, "FCA": 0.0,
            "FBAexOwnSP": 0.0, "FCAexOwnSP": 0.0,
            "FBAexAllSP": 0.0, "FCAexAllSP": 0.0,
        },
        XvaEntity("NetA", "TradeA"): {
            "CVA": 12.5, "DVA": 2.25, "FBA": 0.0, "FCA": 0.0,
            "FBAexOwnSP": 0.0, "FCAexOwnSP": 0.0,
            "FBAexAllSP": 0.0, "FCAexAllSP": 0.0,
        },
    }
