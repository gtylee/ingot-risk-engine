"""Source-only scoped volatility companion; never a claim of full ORE calibration."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.source_calibration_capture import (
    CalibrationCapture, CalibrationEvidence, CalibrationFamily, CalibrationObject,
)
from ingot.adapters.report_inputs.source_volatility_build import build_selected_volatility
from ingot.adapters.report_inputs.source_volatility_selection import (
    select_model_volatilities, select_simulation_volatilities,
)
from ingot.errors import UnsupportedInputError
from ingot.reports.market_calibration_volatility import (
    SCOPED_VOL_CALIBRATION_FILENAME, FxAtmVolatilityCalibration, IrVolatilityCalibration,
    render_volatility_calibration,
)

VOL_CALIBRATION_COVERAGE_FILENAME = "todaysmarketcalibration_volatility_coverage.json"
_VALID_TRADE_TYPES = frozenset({"Swap", "FxForward", "ForwardRateAgreement"})
_VALID_ANALYTICS = frozenset({"npv", "cashflow", "curves", "simulation", "xva"})
_SOURCE_ERROR = (ValueError, RuntimeError, ArithmeticError, OSError, KeyError, ET.ParseError)


@dataclass(frozen=True, slots=True)
class SourceVolatilityReports:
    files: Mapping[str, str]
    row_count: int
    blockers: tuple[str, ...]


def _scope(root: ET.Element) -> bool:
    active = set()
    for node in root.findall("./Analytics/Analytic"):
        if (node.findtext("./Parameter[@name='active']") or "").strip().upper() == "Y":
            active.add(node.get("type"))
    return "simulation" in active and active <= _VALID_ANALYTICS


def _family(section: str) -> str:
    if section in {"SwaptionVolatilities", "CapFloorVolatilities"}:
        return "irVol"
    return "fxVol" if section == "FxVolatilities" else section


def _render(source: Mapping[str, str], evidence, blockers, *, rates=(), fx=()) -> SourceVolatilityReports:
    count = sum(4 + (row.underlying_index_tenor is not None) for row in rates) + 10 * len(fx)
    details = () if not count else (SCOPED_VOL_CALIBRATION_FILENAME,)
    summary = {
        "scope": "source-built ORE volatility metadata without diagnostic grids, ordinary linear Exposure",
        "source_sha256": dict(source),
        "full_market_calibration_complete": False,
        "is_arbitrage_free_note": "Native true is an empty-grid sentinel, not an arbitrage test result.",
        "volatility_cashflow_rows": 0,
        "rows_by_family": {"fxVol": 10 * len(fx), "irVol": count - 10 * len(fx)},
        "objects": evidence,
        "blockers": [{"family": _family(section), "reason": reason} for section, reason in blockers],
    }
    files = {name: render_volatility_calibration(rates, fx) for name in details}
    files[VOL_CALIBRATION_COVERAGE_FILENAME] = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    return SourceVolatilityReports(files, count, tuple(f"{_family(s)}: {x}" for s, x in blockers))


def build_source_volatility_reports(
    entrypoint: Path, *, expected_source: Mapping[str, str] | None = None,
    assembly: ExposureMarketAssembly | None = None, capture: CalibrationCapture | None = None,
) -> SourceVolatilityReports | None:
    """Build only demanded selected objects; leave unrelated analytics unchanged."""
    source = {}
    try:
        raw = entrypoint.read_bytes()
        source["oreXml"] = sha256(raw).hexdigest()
        if expected_source is not None and expected_source.get("oreXml") != source["oreXml"]:
            raise UnsupportedInputError("entrypoint changed after the ordinary calibration report")
        root = ET.fromstring(raw)
        if not _scope(root):
            return None
        flags = root.findall("./Setup/Parameter[@name='lazyMarketBuilding']")
        if len(flags) > 1 or (flags and (flags[0].text or "").strip().lower()
                              not in {"y", "yes", "true", "1"}):
            raise UnsupportedInputError("volatility companion does not enumerate eager native market builds")
        if assembly is None:
            assembly = assemble_exposure_market(
                entrypoint, include_simulation_index_curves=True, include_ccs_calibration_market=False)
        elif assembly.entrypoint != entrypoint.resolve():
            raise UnsupportedInputError("built volatility market belongs to another entrypoint")
        if assembly.source_sha256["oreXml"] != source["oreXml"]:
            raise UnsupportedInputError("source entrypoint changed while planning the volatility report")
        source.update(assembly.source_sha256)
        source["simulationFile"] = assembly.simulation_source.source_sha256
        if expected_source is not None and any(source.get(key) != digest
                                               for key, digest in expected_source.items()):
            raise UnsupportedInputError("source market changed after the ordinary calibration report")
        if not assembly.product_types or not set(assembly.product_types) <= _VALID_TRADE_TYPES:
            raise UnsupportedInputError("volatility companion only covers ordinary linear Exposure portfolios")
        load_exposure_fixings(assembly)
        files = assembly.source_files
        existing = assembly.ccs_calibration_market
        if existing is not None:
            existing.assert_sources_unchanged({
                name: files[name] for name in existing.source_sha256
            })
        simulation = files["simulationFile"].read_bytes()
        market = ET.fromstring(simulation).find("Market")
        if market is None:
            raise UnsupportedInputError("volatility companion requires a source simulation Market")
        config = ET.fromstring(files["curveConfigFile"].read_bytes())
        conventions = ET.fromstring(files["conventionsFile"].read_bytes())
        roles = {name: market.selector for name, market in assembly.roles.items()}
        demands, initial = select_simulation_volatilities(market, roles["simulation"])
        blockers = list(initial)
        try:
            demands += select_model_volatilities(
                simulation, asof=assembly.asof, roles=roles,
                requests=None if existing is None else existing.requests,
            )
        except _SOURCE_ERROR as exc:
            blockers.append(("model calibration", str(exc)))

        groups = defaultdict(list)
        for demand in demands:
            groups[demand.selection.object_reference].append(demand)
        fx_ids = Counter(ref.rsplit("/", 1)[-1] for ref, ds in groups.items()
                         if ds[0].selection.object_type == "FxVolatilities")
        rates, fx, coverage = [], [], []
        for ref, consumers in sorted(groups.items()):
            selection = consumers[0].selection
            section = selection.object_type
            item = {
                "reference": ref,
                "family": _family(section),
                "consumers": tuple(dict(consumer=d.consumer, **asdict(d.selection)) for d in consumers),
            }
            try:
                if section == "FxVolatilities" and fx_ids[ref.rsplit("/", 1)[-1]] > 1:
                    raise UnsupportedInputError("distinct selected FX surfaces collide on a native report ID")
                built = build_selected_volatility(assembly, root, config, conventions, tuple(consumers))
            except _SOURCE_ERROR as exc:
                item.update(status="UNSUPPORTED", reason=str(exc))
                blockers.append((section, f"{ref}: {exc}"))
            else:
                if capture is not None:
                    kind = CalibrationFamily.FX_VOL if section == "FxVolatilities" else CalibrationFamily.IR_VOL
                    capture.add(CalibrationEvidence(
                        CalibrationObject(kind, ref), built.detail,
                        native_non_reported_quotes=built.raw_quote_count if built.detail is None else 0))
                item.update(status=built.status, raw_quote_count=built.raw_quote_count,
                            max_abs_quote_residual=built.max_abs_quote_residual,
                            curve_references=built.curve_references)
                if isinstance(built.detail, IrVolatilityCalibration):
                    rates.append(built.detail)
                elif isinstance(built.detail, FxAtmVolatilityCalibration):
                    fx.append(built.detail)
                else:
                    item["reason"] = "native ATM skips calibration metadata with neither FX yield link"
            coverage.append(item)
        assembly.assert_sources_unchanged()
        return _render(source, coverage, blockers, rates=tuple(rates), fx=tuple(fx))
    except _SOURCE_ERROR as exc:
        if capture is not None:
            capture.blockers.append(f"source volatility evidence: {exc}")
        # Do not publish rows from a changed or otherwise unbound source.
        return _render(source, (), (("all", str(exc)),))
