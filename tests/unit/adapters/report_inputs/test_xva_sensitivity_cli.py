import numpy as np
from pathlib import Path
from types import SimpleNamespace

from ingot.adapters.report_inputs.xva_sensitivity_cli import (
    _base_valuation, _jacobian_rows, _scenario_factor_name,
)
from ingot.adapters.report_inputs.xva_sensitivity_report import (
    report_shift_size as _report_shift_size,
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


def test_classic_xva_report_uses_ore_shift_size_for_volatility_factors():
    assert _report_shift_size(
        SimpleNamespace(key=SimpleNamespace(kind="SWAPTION_VOLATILITY")), 0.004669,
    ) == 0.0
    assert _report_shift_size(
        SimpleNamespace(key=SimpleNamespace(kind="FX_VOLATILITY")), 0.001308,
    ) == 0.0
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
    )

    valuation = _base_valuation(run, "common-draws")

    assert valuation.draws_id == "common-draws"
    assert valuation.path_ids == (3, 7)
    assert dict(valuation.values) == {
        XvaEntity("NetA"): {"CVA": 12.5, "DVA": 2.25},
        XvaEntity("NetA", "TradeA"): {"CVA": 12.5, "DVA": 2.25},
    }
