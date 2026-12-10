import numpy as np

from ingot.adapters.report_inputs.xva_sensitivity_cli import (
    _jacobian_rows, _scenario_factor_name,
)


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
