"""Independent native validation cannot silently accept nonfinite reports."""
import importlib.util
from pathlib import Path

import pytest


_SOURCE = Path(__file__).resolve().parents[3] / "scripts/validate_super_swap_ore.py"
_spec = importlib.util.spec_from_file_location("super_swap_native_validator", _SOURCE)
validator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validator)


@pytest.mark.parametrize("bad", ["NaN", "inf", "-inf"])
def test_nonfinite_report_or_npv_fails_closed(bad):
    good = [{"id": "A", "Value": "10"}]
    invalid = [{"id": "A", "Value": bad}]
    for left, right in ((good, invalid), (invalid, good)):
        with pytest.raises(ValueError, match="nonfinite Value"):
            validator.numeric_error(left, right, ("id",), ("Value",), tol=0.05)
    with pytest.raises(ValueError, match="nonfinite NPV"):
        validator.native_npv_sum([{"NPV(Base)": bad}])


def test_finite_comparison_and_input_lineage(tmp_path):
    left = tmp_path / "original" / "Examples"
    right = tmp_path / "multileg" / "Examples"
    for parent, book in ((left,"original trades"),(right,"one multileg trade")):
        (parent / "Input").mkdir(parents=True)
        (parent / "Case" / "Input").mkdir(parents=True)
        (parent / "Input" / "market.txt").write_text("shared market")
        (parent / "Case" / "Input" / "book.xml").write_text(book)
        (parent / "Case" / "Input" / "other.xml").write_text("common config")
        (parent / "Case" / "Output").mkdir()
        (parent / "Case" / "Output" / "npv.csv").write_text("unverified result")
    base, merged = (validator.input_hashes(parent / "Case") for parent in (left,right))
    assert validator.verify_input_pair(base, merged, "Case/Input/book.xml") == ("Case/Input/book.xml",)
    assert all("Output" not in key for key in base)
    (right / "Input" / "market.txt").write_text("changed market")
    with pytest.raises(ValueError, match="differ only in the selected portfolio"):
        validator.verify_input_pair(base, validator.input_hashes(right / "Case"), "Case/Input/book.xml")
    comparison = validator.numeric_error([{"id":"A","Value":"10"}],
        [{"id":"A","Value":"10.01"}], ("id",), ("Value",), tol=.05)
    assert comparison["max_absolute_errors"]["Value"] == pytest.approx(.01)
    assert validator.native_npv_sum([{"NPV(Base)":"10"},{"NPV(Base)":"-2"}]) == 8.
    with pytest.raises(ValueError, match="empty"):
        validator.native_npv_sum([])
