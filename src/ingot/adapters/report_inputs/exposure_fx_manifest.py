"""Configured deterministic report manifest for the original Exposure FX case.

The caller supplies one selected market and the existing typed forward and
option populations. This module formats those results and marks unbuilt
analytics unavailable; it never reprices or writes report files.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.exposure_fx_manifest_coverage import (
    append_fx_request_coverage,
)
from ingot.adapters.report_inputs.exposure_fx_manifest_rows import (
    build_exposure_fx_report_rows,
)
from ingot.adapters.report_inputs.exposure_fx_manifest_types import (
    COMPLETE, INACTIVE, UNSUPPORTED,
    ExposureFxArtifactStatus, ExposureFxDeterministicReportManifest,
    ExposureFxManifestError, _add_report, _artifact, _output_file,
)
from ingot.adapters.report_inputs.exposure_fx_types import (
    ExposureFxAdditionalResultsPopulation, ExposureFxOptionPopulation,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.ore_definitions.npv import NpvXmlError, parse_npv_report_config
from ingot.reports.additional_result_serialization import (
    ADDITIONAL_RESULTS_FILENAME, render_configured_additional_results,
)
from ingot.reports.additional_result_schema import (
    NativeAdditionalResult, NativeAdditionalResultSet, _PRODUCTS,
)
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report
from ingot.reports.ore_request import OreReportRequestError


def _native_additional_results(items, pricing_engines_file: Path):
    """Attach source pricing configuration metadata to FX report rows.

    Native ORE includes its selected pricing configuration on each live FX
    trade. ``valueDate`` is also emitted as a string for FX forwards even
    though other product schemas use a date result type.
    """
    engine_root = ET.parse(pricing_engines_file).getroot()
    typed = []
    for item in items:
        candidates = [node for node in engine_root.findall("./Product")
                      if node.get("type") == item.product]
        if len(candidates) != 1 or candidates[0].findtext("Engine") != item.engine:
            raise ValueError("native FX pricing-engine metadata differs from priced terms")
        model = (candidates[0].findtext("Model") or "").strip()
        if not model:
            raise ValueError("selected FX pricing model is missing")
        _engine, trade_types, instrument_types, *_ = _PRODUCTS[item.product]
        trade_data = {
            key: NativeAdditionalResult(
                "string" if key == "valueDate" else trade_types[key],
                value.isoformat() if key == "valueDate" else value,
            )
            for key, value in item.trade_data.items()
        }
        trade_data.update({
            "PricingConfigEngine": NativeAdditionalResult("string", item.engine),
            "PricingConfigModel": NativeAdditionalResult("string", model),
            "PricingConfigProductType": NativeAdditionalResult("string", item.product),
        })
        instrument = {
            key: NativeAdditionalResult(instrument_types[key], value)
            for key, value in item.instrument_results.items()
        }
        typed.append(NativeAdditionalResultSet(
            item.trade_id, trade_data, instrument, item.multiplier,
        ))
    return tuple(typed)


def build_original_exposure_fx_deterministic_manifest(
    ore_xml: str | Path,
    *,
    assembly: ExposureMarketAssembly,
    forward_population: ExposureFxAdditionalResultsPopulation,
    option_population: ExposureFxOptionPopulation,
) -> ExposureFxDeterministicReportManifest:
    """Combine existing raw FX valuation populations into requested report files."""
    source = Path(ore_xml).resolve()
    try:
        raw = source.read_bytes()
        root = ET.fromstring(raw)
        request = read_ore_report_request(root)
        config = parse_npv_report_config(root)
        if request.base_currency:
            config = replace(config, base_currency=request.base_currency)
    except (OSError, ET.ParseError, OreReportRequestError, NpvXmlError) as exc:
        raise ExposureFxManifestError("cannot parse original FX report request") from exc
    if (not isinstance(assembly, ExposureMarketAssembly)
            or assembly.entrypoint != source
            or not isinstance(forward_population, ExposureFxAdditionalResultsPopulation)
            or not isinstance(option_population, ExposureFxOptionPopulation)):
        raise ExposureFxManifestError("manifest requires matching precomputed FX source populations")
    if assembly.source_sha256.get("oreXml") != sha256(raw).hexdigest():
        raise ExposureFxManifestError("FX market assembly belongs to different entrypoint bytes")
    if not config.active or "npv" not in request.active_by_name:
        raise ExposureFxManifestError("original FX NPV analytic must be active")
    if config.base_currency not in {"EUR", "USD"}:
        raise ExposureFxManifestError("original FX NPV baseCurrency is unsupported")

    rows = build_exposure_fx_report_rows(
        source, assembly, config, forward_population, option_population,
    )
    npv_analytic = request.by_name["npv"]
    npv_file = _output_file(npv_analytic, "outputFileName", "npv.csv")
    reports: dict[str, str] = {}
    _add_report(reports, npv_file, render_ore_npv_report(
        rows.npv_rows, number_format=OreNpvNumberFormat.SOURCE_FIXED,
    ))
    statuses = [
        _artifact("npv", "npv", True, (npv_file,), row_count=len(rows.npv_rows)),
    ]
    if config.additional_results:
        additional = render_configured_additional_results(
            config, _native_additional_results(
                rows.additional_result_rows, assembly.source_files["pricingEnginesFile"],
            ),
        )
        _add_report(reports, ADDITIONAL_RESULTS_FILENAME, additional)
        statuses.append(_artifact(
            "additional_results", "npv", True, (ADDITIONAL_RESULTS_FILENAME,),
            row_count=max(0, len(additional.splitlines()) - 1),
        ))
    else:
        statuses.append(_artifact("additional_results", "npv", False))

    coverage = append_fx_request_coverage(request, assembly, reports, statuses)
    digest_data = {
        "source_entrypoint_sha256": sha256(raw).hexdigest(),
        "market_source_sha256": dict(rows.source_sha256),
        "reports": reports,
    }
    valuation_digest = sha256(json.dumps(
        digest_data, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    return ExposureFxDeterministicReportManifest(
        sha256(raw).hexdigest(), assembly.source_sha256, valuation_digest,
        reports, tuple(statuses), tuple(request.active_by_name), rows.trade_ids,
        rows.npv_rows, rows.additional_result_rows, rows.cashflow_results, coverage,
    )


__all__ = [
    "COMPLETE", "UNSUPPORTED", "INACTIVE", "ExposureFxManifestError",
    "ExposureFxArtifactStatus", "ExposureFxDeterministicReportManifest",
    "build_original_exposure_fx_deterministic_manifest",
]
