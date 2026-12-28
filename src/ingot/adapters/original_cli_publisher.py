"""Publish one prepared original report bundle."""

from pathlib import Path

from ingot.reports.publication import publish_report_generation

MANIFEST_FILENAME = "ingot_original_report_manifest.json"
MANIFEST_SCHEMA = "ingot-original-cli-report-manifest-v2"
LEGACY_MANIFEST_SCHEMA = "ingot-original-cli-report-manifest-v1"


def publish_original_cli_reports(bundle, output_dir: Path) -> dict[str, object]:
    output_dir = Path(output_dir).resolve()
    names = publish_report_generation(
        bundle.reports, output_dir, manifest_name=MANIFEST_FILENAME,
        schema=MANIFEST_SCHEMA, legacy_schema=LEGACY_MANIFEST_SCHEMA,
        metadata=bundle.generation_metadata,
        protected_input_names=bundle.protected_input_names)
    return {
        "ordinary_request_complete": bundle.complete,
        "core_analytics_complete": bundle.core_analytics_complete,
        "published_report_names": names,
        "output_path": str(output_dir),
        "diagnostic": bundle.diagnostic,
    }
