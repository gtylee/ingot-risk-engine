"""Portable raw-source and recorded-reference paths for tests.

The corpus is staged and verified by scripts/stage_test_sources.py. Oracle
executables and independently generated native outputs are separately opt-in.
"""
from hashlib import sha256
import json
import os
from pathlib import Path

_REPOSITORY = Path(__file__).resolve().parents[2]
_MANIFEST = _REPOSITORY / "tests/fixtures/ore_source_manifest.json"


def verify_source_receipt(root: Path) -> dict:
    """Fail closed on a configured but absent, stale or incomplete corpus."""
    manifest_bytes = _MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = {
        "public_commit": manifest["public_commit"],
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "native_file_count": len(manifest["files_sha256"]),
        "recorded_file_count": len(manifest["recorded_files_sha256"]),
        "minimal_setup_default_market_sha256": manifest["minimal_setup_default_market_sha256"],
    }
    try:
        receipt = json.loads((root / "source-receipt.json").read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Test source receipt unavailable at {root}; run scripts/stage_test_sources.py"
        ) from exc
    if receipt != expected:
        raise RuntimeError(
            f"Test source receipt does not match the committed manifest: {root}; "
            "stage a fresh corpus with scripts/stage_test_sources.py"
        )
    return manifest


_configured = os.environ.get("INGOT_TEST_SOURCE_ROOT")
SOURCE_ROOT = Path(_configured or _REPOSITORY / ".test-sources").resolve()
if _configured or os.environ.get("CI") or SOURCE_ROOT.exists():
    verify_source_receipt(SOURCE_ROOT)
    os.environ.setdefault("INGOT_TEST_SOURCE_ROOT", str(SOURCE_ROOT))
NATIVE_ROOT = SOURCE_ROOT / "native"
NATIVE_EXAMPLES = NATIVE_ROOT / "Examples"
RECORDED_EXAMPLES = SOURCE_ROOT / "recorded" / "Examples"
PYTHONORE_ROOT = SOURCE_ROOT / "pythonore"
PYTHONORE_EXAMPLES = PYTHONORE_ROOT / "Examples"

# Only opt-in independent oracle tests need a historical Git checkout or executable.
ORE_GIT_ROOT = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", SOURCE_ROOT / "ore-git"))
NATIVE_OUTPUT_ROOT = Path(
    os.environ.get("INGOT_NATIVE_OUTPUT_ROOT", SOURCE_ROOT / "native-oracle-output"))
