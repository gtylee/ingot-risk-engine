from pathlib import Path

import pytest

from ingot.provenance import (canonical_digest, canonical_json, digest_files,
                              sha256_file, validate_logical_path)


def test_mapping_order_is_canonical_in_nested_values():
    left = {"policies": {"fixings": "observed", "curves": {"EUR": "OIS", "USD": "SOFR"}}}
    right = {"policies": {"curves": {"USD": "SOFR", "EUR": "OIS"}, "fixings": "observed"}}
    assert canonical_digest(left) == canonical_digest(right)
    assert canonical_json(left) == canonical_json(right)


def test_canonical_digest_rejects_nonfinite_callbacks_and_absolute_paths(tmp_path):
    with pytest.raises(ValueError, match="non-finite"):
        canonical_digest({"quote": float("inf")})
    with pytest.raises(ValueError, match="callbacks"):
        canonical_digest({"callback": lambda: 1})
    with pytest.raises(ValueError, match="filesystem paths"):
        canonical_digest({"path": tmp_path / "market.txt"})
    with pytest.raises(ValueError, match="absolute filesystem paths"):
        canonical_digest({"path": str(tmp_path / "market.txt")})


def test_streamed_file_and_named_source_hashes_ignore_relocation_and_mapping_order(tmp_path):
    first = tmp_path / "left" / "quote.csv"
    second = tmp_path / "right" / "quote.csv"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"instrument,quote\nEUR-OIS-1Y,0.025\n")
    second.write_bytes(first.read_bytes())
    assert sha256_file(first, chunk_size=3) == sha256_file(second, chunk_size=7)
    assert digest_files({"Input/quote.csv": first, "Input/config.xml": first}) == digest_files(
        {"Input/config.xml": second, "Input/quote.csv": second}
    )


@pytest.mark.parametrize("name", ["../escape", "/absolute/file", "Input/../quote.csv", "C:/quote.csv", "Input\\quote.csv"])
def test_logical_paths_reject_traversal_and_platform_specific_absolute_paths(name):
    with pytest.raises(ValueError):
        validate_logical_path(name)


def test_named_source_hash_changes_when_content_changes(tmp_path):
    source = tmp_path / "source"
    source.write_text("quote=0.025", encoding="utf-8")
    before = digest_files({"Input/quotes.txt": source})
    source.write_text("quote=0.026", encoding="utf-8")
    assert digest_files({"Input/quotes.txt": source}) != before
