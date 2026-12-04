import pytest

from ingot.validation.compare import ComparisonError, compare_csv


def csv(path, body):
    path.write_text(body, encoding="utf-8")
    return path


def test_compares_numeric_tolerance_and_exact_fields(tmp_path):
    ref = csv(tmp_path / "ref.csv", "#TradeId,NPV,BaseCurrency\nT1,100.0,EUR\n")
    got = csv(tmp_path / "got.csv", "#TradeId,NPV,BaseCurrency\nT1,100.0000005,EUR\n")
    result = compare_csv(ref, got, key_columns=("#TradeId",), numeric_columns=("NPV",),
                         atol=1e-6, rtol=0)
    assert result.row_count == 1
    assert result.max_absolute_error["NPV"] == pytest.approx(5e-7)


def test_rejects_schema_change(tmp_path):
    ref = csv(tmp_path / "ref.csv", "TradeId,NPV\nT1,10\n")
    got = csv(tmp_path / "got.csv", "TradeId,NPV,Extra\nT1,10,x\n")
    with pytest.raises(ComparisonError, match="schema mismatch"):
        compare_csv(ref, got, key_columns=("TradeId",), numeric_columns=("NPV",))


def test_preserves_duplicate_key_multiplicity(tmp_path):
    ref = csv(tmp_path / "ref.csv", "TradeId,LegNo,CashflowNo,Amount\nT1,0,1,2\nT1,0,1,3\n")
    got = csv(tmp_path / "got.csv", "TradeId,LegNo,CashflowNo,Amount\nT1,0,1,2\n")
    with pytest.raises(ComparisonError, match="multiplicity"):
        compare_csv(ref, got, key_columns=("TradeId", "LegNo", "CashflowNo"),
                    numeric_columns=("Amount",))


def test_rejects_missing_and_extra_keys(tmp_path):
    ref = csv(tmp_path / "ref.csv", "TradeId,NPV\nT1,10\nT2,20\n")
    got = csv(tmp_path / "got.csv", "TradeId,NPV\nT1,10\nT3,20\n")
    with pytest.raises(ComparisonError, match="row-key mismatch"):
        compare_csv(ref, got, key_columns=("TradeId",), numeric_columns=("NPV",))


def test_rejects_duplicate_identity_even_when_values_match(tmp_path):
    ref = csv(tmp_path / "ref.csv", "TradeId,NPV\nT1,10\nT1,10\n")
    got = csv(tmp_path / "got.csv", "TradeId,NPV\nT1,10\nT1,10\n")
    with pytest.raises(ComparisonError, match="duplicate row key"):
        compare_csv(ref, got, key_columns=("TradeId",), numeric_columns=("NPV",))


def test_checks_every_numeric_and_exact_text_field(tmp_path):
    ref = csv(tmp_path / "ref.csv", "TradeId,NPV,Currency\nT1,10,EUR\n")
    got = csv(tmp_path / "got.csv", "TradeId,NPV,Currency\nT1,10.1,USD\n")
    with pytest.raises(ComparisonError, match="exact field mismatch"):
        compare_csv(ref, got, key_columns=("TradeId",), numeric_columns=("NPV",), atol=1)


def test_non_numeric_sentinel_must_match_exactly(tmp_path):
    ref = csv(tmp_path / "ref.csv", "TradeId,FixingValue\nT1,#N/A\n")
    got = csv(tmp_path / "got.csv", "TradeId,FixingValue\nT1,0\n")
    with pytest.raises(ComparisonError, match="non-numeric"):
        compare_csv(ref, got, key_columns=("TradeId",), numeric_columns=("FixingValue",))


def test_enforces_numeric_tolerance(tmp_path):
    ref = csv(tmp_path / "ref.csv", "TradeId,NPV\nT1,10\n")
    got = csv(tmp_path / "got.csv", "TradeId,NPV\nT1,10.01\n")
    with pytest.raises(ComparisonError, match="tolerance"):
        compare_csv(ref, got, key_columns=("TradeId",), numeric_columns=("NPV",),
                    atol=1e-6, rtol=0)
