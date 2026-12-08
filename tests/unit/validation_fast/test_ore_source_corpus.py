"""The portable corpus must preserve source and recorded evidence separately."""
from hashlib import sha256
from pathlib import Path

import pytest

from tests.fixtures.test_source_roots import (
    NATIVE_ROOT, PYTHONORE_ROOT, SOURCE_ROOT, verify_source_receipt,
)


def _hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def test_public_pinned_sources_and_recorded_outputs_have_exact_receipts():
    if not SOURCE_ROOT.exists():
        pytest.skip("stage the raw ORE test corpus to run this regression")
    manifest = verify_source_receipt(SOURCE_ROOT)
    assert _hashes(NATIVE_ROOT) == manifest["files_sha256"]
    assert _hashes(SOURCE_ROOT / "recorded") == manifest["recorded_files_sha256"]
    assert all(
        "ExpectedOutput" not in Path(relative).parts and "Output" not in Path(relative).parts
        for relative in manifest["files_sha256"]
    )
    expected_variant = {
        relative: digest for relative, digest in manifest["files_sha256"].items()
        if relative.startswith("Examples/")
    }
    expected_variant["Examples/MinimalSetup/Input/ore.xml"] = (
        manifest["minimal_setup_default_market_sha256"])
    assert _hashes(PYTHONORE_ROOT) == expected_variant


def test_missing_or_invalid_corpus_receipt_fails_closed(tmp_path):
    with pytest.raises(RuntimeError, match="receipt unavailable"):
        verify_source_receipt(tmp_path)
    (tmp_path / "source-receipt.json").write_text("{}")
    with pytest.raises(RuntimeError, match="does not match"):
        verify_source_receipt(tmp_path)
