"""Raw-source coverage for the two pinned CurveBuilding curves.csv requests.

Only verified Python curve builders contribute values. The API reports
per-column coverage and never writes a partial curves.csv.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_market_selection import (
    MarketSelectionError,
    ResolvedMarketRole,
    resolve_pricing_configuration,
)
from ingot.market.example51 import build_example51_eur_closure
from ingot.market_builders.exposure_eur import (
    ExposureEurSources,
    build_exposure_eur_closure,
)
from ingot.market_builders.exposure_usd import (
    ExposureUsdSources,
    build_exposure_usd_closure,
)
from ingot.market_builders.exposure_usd6m import build_exposure_usd6m_closure
from ingot.market_builders.exposure_usd_in_eur import (
    ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)
from ingot.market_builders.curvebuilding_raw import (
    CurveBuildingRawSources,
    build_curvebuilding_raw_curves,
)
from ingot.reports.ore_curves_request import (
    CurvesRequest,
    UnsupportedCurvesReport,
    _grid,
)
from ingot.reports.schema import csv_report, format_number


ORE_SOURCE_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
CURVEBUILDING_CASES = (
    "CurveBuilding/ore_discountratio_eur.xml",
    "CurveBuilding/ore_consistency_ois.xml",
)
_PINNED_CASES = {
    "CurveBuilding/ore_discountratio_eur.xml": {
        "ore.xml": "f6f3da90c56284b4edbd9a8ee1935cee5017ef60f4a4deb4c0d3cf2720c5e9f4",
        "curveConfigFile": "39d4e90393d87cebe5643dd037d9b7ac0fd5e22f80f5a706e176c5e9bdcd80eb",
        "marketConfigFile": "cea74fcdc8930805743db7e7e91e709a090a86fb4380b5a44aac556aa5f5dd37",
    },
    "CurveBuilding/ore_consistency_ois.xml": {
        "ore.xml": "48b022abd8b8202bf7dee4255c049e337756564e00e93d09fd9353528eca618b",
        "curveConfigFile": "56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f",
        "marketConfigFile": "efab25ee9fa6883c75b2d8ada72bbdb38deb294834e6639570777acb6ddd6433",
    },
}
_SHARED_INPUT_HASHES = {
    "conventionsFile": "50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef",
    "marketDataFile": "9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa",
    "verifiedBuilderCurveConfigFile": "56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f",
}


def _valid_hashes(hashes: tuple[tuple[str, str], ...]) -> bool:
    return (
        bool(hashes)
        and len({key for key, _ in hashes}) == len(hashes)
        and all(
            key
            and len(digest) == 64
            and all(character in "0123456789abcdef" for character in digest)
            for key, digest in hashes
        )
    )


@dataclass(frozen=True, slots=True)
class CurveBuildingColumn:
    role: str
    name: str
    reference: str
    values: tuple[float, ...] | None
    source_hashes: tuple[tuple[str, str], ...]
    blocker: str = ""

    def __post_init__(self) -> None:
        if self.role not in {"discount", "yield", "index", "inflation", "credit"}:
            raise ValueError("unknown ORE curves column role")
        if not self.name or not self.reference:
            raise ValueError("curves column identity is incomplete")
        hashes = tuple(self.source_hashes)
        if self.values is None:
            if not self.blocker or hashes:
                raise ValueError("blocked curves column needs a reason and no source claim")
        else:
            values = tuple(float(value) for value in self.values)
            if (
                self.blocker
                or not _valid_hashes(hashes)
                or any(not isfinite(value) or value <= 0 for value in values)
            ):
                raise ValueError("computed curves column needs positive values and raw sources")
            object.__setattr__(self, "values", values)
        object.__setattr__(self, "source_hashes", hashes)

    @property
    def computed(self) -> bool:
        return self.values is not None


@dataclass(frozen=True, slots=True)
class CurveBuildingCurvesCoverage:
    case_id: str
    asof: date
    request: CurvesRequest
    selected_market_configuration: str
    grid: tuple[tuple[str, date], ...]
    columns: tuple[CurveBuildingColumn, ...]
    source_hashes: tuple[tuple[str, str], ...]
    market_calibration_blocker: str = ""

    def __post_init__(self) -> None:
        grid = tuple(self.grid)
        columns = tuple(self.columns)
        hashes = tuple(self.source_hashes)
        if (
            self.case_id not in CURVEBUILDING_CASES
            or not isinstance(self.request, CurvesRequest)
            or not self.selected_market_configuration
            or not grid
            or not columns
            or any(not isinstance(column, CurveBuildingColumn) for column in columns)
            or len({column.name for column in columns}) != len(columns)
            or any(
                not isinstance(tenor, str)
                or not tenor
                or not isinstance(sampled, date)
                for tenor, sampled in grid
            )
            or any(right[1] <= left[1] for left, right in zip(grid, grid[1:]))
            or not _valid_hashes(hashes)
            or any(
                column.values is not None and len(column.values) != len(grid)
                for column in columns
            )
            or any(
                column.computed and column.source_hashes != hashes
                for column in columns
            )
        ):
            raise ValueError("CurveBuilding curves coverage manifest is incomplete")
        if self.request.output_todays_market_calibration and not self.market_calibration_blocker:
            raise ValueError("requested market calibration companion needs a capability result")
        if not self.request.output_todays_market_calibration and self.market_calibration_blocker:
            raise ValueError("unrequested market calibration companion cannot have a blocker")
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "source_hashes", hashes)

    @property
    def computed_column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns if column.computed)

    @property
    def blocked_columns(self) -> tuple[CurveBuildingColumn, ...]:
        return tuple(column for column in self.columns if not column.computed)

    @property
    def complete_curves_csv_available(self) -> bool:
        return not self.blocked_columns

    @property
    def complete_original_request_available(self) -> bool:
        return self.complete_curves_csv_available and not self.market_calibration_blocker

    @property
    def blockers(self) -> tuple[str, ...]:
        result = tuple(
            f"{column.role} {column.name} ({column.reference}): {column.blocker}"
            for column in self.blocked_columns
        )
        if self.market_calibration_blocker:
            result += (self.market_calibration_blocker,)
        return result

    def render_curves_csv(self) -> str:
        """Render the complete curves.csv, independent of the companion report."""
        if self.blocked_columns:
            first = self.blocked_columns[0]
            raise UnsupportedCurvesReport(
                "complete selected CurveBuilding curves.csv unavailable; first blocker: "
                f"{first.role} {first.name} ({first.reference}): {first.blocker}"
            )
        rows = [
            (
                tenor,
                sampled.isoformat(),
                *(
                    format_number(column.values[row_index], 15)
                    for column in self.columns
                    if column.values is not None
                ),
            )
            for row_index, (tenor, sampled) in enumerate(self.grid)
        ]
        return csv_report(("Tenor", "Date", *(column.name for column in self.columns)), rows)


def _parameter(root: ET.Element, name: str) -> str:
    found = root.findall(f"./Setup/Parameter[@name='{name}']")
    if len(found) != 1 or not (found[0].text or "").strip():
        raise UnsupportedCurvesReport(f"original ORE Setup {name} is missing or ambiguous")
    return (found[0].text or "").strip()


def _raw_file(input_dir: Path, root: ET.Element, key: str) -> tuple[Path, bytes]:
    raw_path = input_dir / _parameter(root, key)
    if raw_path.is_symlink() or not raw_path.is_file():
        raise UnsupportedCurvesReport(f"original ORE {key} must be a regular raw input file")
    path = raw_path.resolve()
    return path, path.read_bytes()


def _check_hash(name: str, raw: bytes, expected: str) -> str:
    actual = sha256(raw).hexdigest()
    if actual != expected:
        raise UnsupportedCurvesReport(f"modified or unsupported CurveBuilding source: {name}")
    return actual


def _inflation_mappings(market_xml: bytes, configuration: str) -> Mapping[str, str]:
    try:
        root = ET.fromstring(market_xml)
    except ET.ParseError as exc:
        raise UnsupportedCurvesReport("invalid raw TodayMarket XML") from exc
    if root.tag != "TodaysMarket":
        raise UnsupportedCurvesReport("TodaysMarket root is required")

    def selected_id(config_id: str) -> str | None:
        found = [node for node in root.findall("./Configuration") if node.get("id", "default") == config_id]
        if len(found) > 1:
            raise UnsupportedCurvesReport(f"duplicate Configuration id={config_id!r}")
        if not found:
            return None
        values = [node for node in found[0] if node.tag == "ZeroInflationIndexCurvesId"]
        if len(values) > 1 or any(child.attrib for child in values):
            raise UnsupportedCurvesReport("ambiguous ZeroInflationIndexCurvesId")
        return (values[0].text or "").strip() if values else None

    default_id = selected_id("default") or "default"
    section_id = selected_id(configuration) or default_id
    sections = [
        node for node in root.findall("./ZeroInflationIndexCurves")
        if node.get("id", "default") == section_id
    ]
    if len(sections) > 1:
        raise UnsupportedCurvesReport(f"duplicate ZeroInflationIndexCurves id={section_id!r}")
    if not sections:
        return {}
    result = {}
    for node in sections[0]:
        if node.tag != "ZeroInflationIndexCurve" or set(node.attrib) != {"name"}:
            raise UnsupportedCurvesReport("unsupported zero-inflation curve mapping")
        key = node.get("name", "").strip()
        value = (node.text or "").strip()
        if not key or not value or key in result:
            raise UnsupportedCurvesReport("empty or duplicate zero-inflation curve mapping")
        result[key] = value
    return result


def _selected_columns(market_path: Path, market_xml: bytes, configuration: str) -> tuple[
    ResolvedMarketRole, tuple[tuple[str, str, str], ...]
]:
    try:
        market = resolve_pricing_configuration(market_path, configuration)
    except MarketSelectionError as exc:
        raise UnsupportedCurvesReport(f"raw pricing market selection failed: {exc}") from exc
    sections = (
        ("discount", "DiscountingCurves"),
        ("yield", "YieldCurves"),
        ("index", "IndexForwardingCurves"),
        ("inflation", "ZeroInflationIndexCurves"),
        ("credit", "DefaultCurves"),
    )
    result: list[tuple[str, str, str]] = []
    for role, section in sections:
        mapping = (
            _inflation_mappings(market_xml, configuration)
            if section == "ZeroInflationIndexCurves"
            else market.objects[section].values
        )
        result.extend((role, name, reference) for name, reference in sorted(mapping.items()))
    if not result:
        raise UnsupportedCurvesReport("selected configuration has no curves-report objects")
    if len({name for _, name, _ in result}) != len(result):
        raise UnsupportedCurvesReport("curves-report names are not unique")
    return market, tuple(result)


def _normal_form(node: ET.Element) -> tuple:
    return (
        node.tag,
        tuple(sorted(node.attrib.items())),
        (node.text or "").strip(),
        tuple(_normal_form(child) for child in node),
    )


def _curve_nodes(raw: bytes) -> Mapping[str, ET.Element]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise UnsupportedCurvesReport("invalid raw CurveConfiguration XML") from exc
    if root.tag != "CurveConfiguration":
        raise UnsupportedCurvesReport("CurveConfiguration root is required")
    nodes = root.findall("./YieldCurves/YieldCurve")
    result: dict[str, ET.Element] = {}
    for node in nodes:
        curve_id = (node.findtext("CurveId") or "").strip()
        if not curve_id or curve_id in result:
            raise UnsupportedCurvesReport("raw YieldCurve IDs are empty or duplicated")
        result[curve_id] = node
    return result


def _reference(reference: str) -> tuple[str, str] | None:
    parts = reference.split("/")
    if len(parts) != 3 or parts[0] != "Yield" or not parts[1] or not parts[2]:
        return None
    return parts[1], parts[2]


def _curve_from_snapshot(snapshot) -> ql.YieldTermStructure:
    if snapshot.curve_id != "EUR6M" or snapshot.day_counter != "A365F" or not snapshot.knots:
        raise UnsupportedCurvesReport("Example 51 EUR6M snapshot has unexpected curve identity")
    curve = ql.DiscountCurve(
        [ql.Date(day.day, day.month, day.year) for day, _ in snapshot.knots],
        [float(value) for _, value in snapshot.knots],
        ql.Actual365Fixed(),
    )
    curve.enableExtrapolation()
    return curve


def _verified_candidates(
    selected: tuple[tuple[str, str, str], ...],
    curve_config: Mapping[str, ET.Element],
    builder_config: Mapping[str, ET.Element],
    builder_curve_config_path: Path,
    conventions_path: Path,
    market_data_path: Path,
    shared_input_dir: Path,
    asof: date,
    case_id: str,
    actual_curve_config_path: Path,
) -> tuple[dict[str, ql.YieldTermStructure], dict[str, str]]:
    supported_ids = {
        "EUR1D", "EUR3M", "USD1D", "USD3M", "USD6M", "EUR6M", "USD-IN-EUR",
        "GBP1D", "GBP3M", "GBP6M", "CHF1D", "CHF3M", "CHF6M", "JPY1D", "JPY6M",
    }
    cross_ids = {"EUR-IN-USD", "GBP-IN-USD", "GBP-IN-EUR"}
    wanted: dict[str, str] = {}
    blockers: dict[str, str] = {}
    for _, name, reference in selected:
        parsed = _reference(reference)
        if parsed is None:
            blockers[reference] = "only direct Yield/<currency>/<curveId> sources are supported"
            continue
        currency, curve_id = parsed
        actual = curve_config.get(curve_id)
        baseline = builder_config.get(curve_id)
        if curve_id in cross_ids:
            if case_id != "CurveBuilding/ore_discountratio_eur.xml":
                blockers[reference] = "cross-currency discount-ratio recipe is not selected by this raw case"
            elif actual is None or (actual.findtext("Currency") or "").strip() != currency:
                blockers[reference] = "selected cross-currency source differs from its raw curve identity"
            else:
                # These three custom definitions are checked against their exact
                # pinned raw config and conventions by the dedicated builder.
                wanted[reference] = curve_id
            continue
        if actual is None or baseline is None:
            blockers[reference] = "raw and verified builder curve definitions must both exist"
            continue
        if (actual.findtext("Currency") or "").strip() != currency:
            blockers[reference] = "selected currency differs from raw YieldCurve currency"
            continue
        if _normal_form(actual) != _normal_form(baseline):
            blockers[reference] = "raw curve definition differs from verified builder recipe"
            continue
        if curve_id not in supported_ids:
            blockers[reference] = "no verified Python builder exists for this curve recipe"
            continue
        wanted[reference] = curve_id

    candidates: dict[str, ql.YieldTermStructure] = {}
    sources = ExposureUsdSources(
        builder_curve_config_path, conventions_path, market_data_path, asof
    )
    wanted_ids = set(wanted.values())
    raw_curve_ids = wanted_ids & {
        "GBP1D", "GBP3M", "GBP6M", "CHF1D", "CHF3M", "CHF6M", "JPY1D", "JPY6M",
        "EUR-IN-USD", "GBP-IN-USD", "GBP-IN-EUR",
    }
    if raw_curve_ids:
        raw_config = (
            actual_curve_config_path
            if case_id == "CurveBuilding/ore_discountratio_eur.xml"
            else builder_curve_config_path
        )
        closure = build_curvebuilding_raw_curves(
            CurveBuildingRawSources(
                raw_config, builder_curve_config_path, conventions_path, market_data_path, asof
            )
        )
        if closure.asof != asof:
            raise UnsupportedCurvesReport("raw CurveBuilding builder asof differs from original request")
        raw_curves = closure.curves
        for reference, curve_id in wanted.items():
            if curve_id in raw_curve_ids and curve_id in raw_curves:
                candidates[reference] = raw_curves[curve_id]
    if wanted_ids & {"EUR1D", "EUR3M"} and "USD-IN-EUR" not in wanted_ids:
        eur = build_exposure_eur_closure(
            ExposureEurSources(builder_curve_config_path, conventions_path, market_data_path, asof)
        )
        if eur.asof != asof:
            raise UnsupportedCurvesReport("verified EUR builder asof differs from original request")
        candidates.update({"Yield/EUR/EUR1D": eur.eur1d, "Yield/EUR/EUR3M": eur.eur3m})
    if wanted_ids & {"USD1D", "USD3M"} and not wanted_ids & {"USD6M", "USD-IN-EUR"}:
        usd = build_exposure_usd_closure(sources)
        if usd.asof != asof:
            raise UnsupportedCurvesReport("verified USD builder asof differs from original request")
        candidates.update({"Yield/USD/USD1D": usd.usd1d, "Yield/USD/USD3M": usd.usd3m})
    if "USD6M" in wanted_ids:
        usd6m = build_exposure_usd6m_closure(sources)
        if usd6m.asof != asof:
            raise UnsupportedCurvesReport("verified USD6M builder asof differs from original request")
        candidates.update({
            "Yield/USD/USD1D": usd6m.usd1d,
            "Yield/USD/USD3M": usd6m.usd3m,
            "Yield/USD/USD6M": usd6m.usd6m,
        })
    if "USD-IN-EUR" in wanted_ids:
        cross = build_exposure_usd_in_eur_closure(
            ExposureUsdInEurSources(
                builder_curve_config_path, conventions_path, market_data_path, asof
            )
        )
        if cross.asof != asof:
            raise UnsupportedCurvesReport("verified cross-currency builder asof differs from request")
        candidates.update({
            "Yield/EUR/EUR1D": cross.eur1d,
            "Yield/EUR/EUR3M": cross.eur3m,
            "Yield/USD/USD3M": cross.usd3m,
            "Yield/USD/USD-IN-EUR": cross.usd_in_eur,
        })
    if "EUR6M" in wanted_ids:
        example = build_example51_eur_closure(shared_input_dir)
        if example.asof != asof:
            raise UnsupportedCurvesReport("verified EUR6M builder asof differs from request")
        candidates["Yield/EUR/EUR6M"] = _curve_from_snapshot(example.euribor_6m)

    for reference in wanted:
        if reference not in candidates:
            blockers[reference] = "verified curve builder did not produce the selected source"
    return candidates, blockers


def _sample_curve(
    curve: ql.YieldTermStructure, asof: date, grid: tuple[tuple[str, date], ...]
) -> tuple[float, ...]:
    expected = ql.Date(asof.day, asof.month, asof.year)
    if curve.referenceDate() != expected:
        raise UnsupportedCurvesReport("verified builder curve reference date differs from raw asof")
    values = tuple(
        float(curve.discount(ql.Date(day.day, day.month, day.year), True))
        for _, day in grid
    )
    if any(not isfinite(value) or value <= 0 for value in values):
        raise UnsupportedCurvesReport("verified source curve produced invalid discount factors")
    return values


def inspect_curvebuilding_curves_report(
    ore_xml_path: str | Path,
) -> CurveBuildingCurvesCoverage:
    """Build source-bound coverage for one unchanged pinned CurveBuilding input.

    Curve columns are computed from raw market inputs using existing verified
    Python builders. Unsupported objects remain explicit blockers; the renderer
    refuses to produce a partial CSV. The optional market-calibration companion
    is reported separately from curves.csv.
    """
    entrypoint = Path(ore_xml_path)
    if entrypoint.is_symlink() or not entrypoint.is_file():
        raise UnsupportedCurvesReport("original CurveBuilding entrypoint must be a regular raw XML file")
    ore_bytes = entrypoint.read_bytes()
    try:
        root = ET.fromstring(ore_bytes)
    except ET.ParseError as exc:
        raise UnsupportedCurvesReport("invalid original ORE XML") from exc
    if root.tag != "ORE":
        raise UnsupportedCurvesReport("ORE root is required")
    case_id = f"{entrypoint.parent.parent.name}/{entrypoint.name}"
    if case_id not in CURVEBUILDING_CASES:
        raise UnsupportedCurvesReport("entrypoint is outside the two pinned CurveBuilding cases")
    expected = _PINNED_CASES[case_id]
    source_hashes: dict[str, str] = {
        "ore.xml": _check_hash("ore.xml", ore_bytes, expected["ore.xml"])
    }
    request = CurvesRequest.from_ore_xml(ore_bytes)
    try:
        asof = date.fromisoformat(_parameter(root, "asofDate"))
    except ValueError as exc:
        raise UnsupportedCurvesReport("original asofDate must be ISO calendar date") from exc
    input_dir = entrypoint.parent
    curve_config_path, curve_config_bytes = _raw_file(input_dir, root, "curveConfigFile")
    conventions_path, conventions_bytes = _raw_file(input_dir, root, "conventionsFile")
    market_data_path, market_data_bytes = _raw_file(input_dir, root, "marketDataFile")
    market_config_path, market_config_bytes = _raw_file(input_dir, root, "marketConfigFile")
    source_hashes["curveConfigFile"] = _check_hash(
        "curveConfigFile", curve_config_bytes, expected["curveConfigFile"]
    )
    source_hashes["marketConfigFile"] = _check_hash(
        "marketConfigFile", market_config_bytes, expected["marketConfigFile"]
    )
    source_hashes["conventionsFile"] = _check_hash(
        "conventionsFile", conventions_bytes, _SHARED_INPUT_HASHES["conventionsFile"]
    )
    source_hashes["marketDataFile"] = _check_hash(
        "marketDataFile", market_data_bytes, _SHARED_INPUT_HASHES["marketDataFile"]
    )
    builder_curve_config_path = market_data_path.parent / "curveconfig.xml"
    if builder_curve_config_path.is_symlink() or not builder_curve_config_path.is_file():
        raise UnsupportedCurvesReport("verified shared curveconfig.xml must be a regular raw input")
    builder_curve_config_path = builder_curve_config_path.resolve()
    builder_curve_config_bytes = builder_curve_config_path.read_bytes()
    source_hashes["verifiedBuilderCurveConfigFile"] = _check_hash(
        "verifiedBuilderCurveConfigFile",
        builder_curve_config_bytes,
        _SHARED_INPUT_HASHES["verifiedBuilderCurveConfigFile"],
    )
    if conventions_path.parent != market_data_path.parent:
        raise UnsupportedCurvesReport("conventions and market quotes must share the pinned input directory")
    selected_market, selected = _selected_columns(
        market_config_path, market_config_bytes, request.configuration
    )
    actual_curve_config = _curve_nodes(curve_config_bytes)
    builder_curve_config = _curve_nodes(builder_curve_config_bytes)
    grid = _grid(asof, request)
    candidates, candidate_blockers = _verified_candidates(
        selected,
        actual_curve_config,
        builder_curve_config,
        builder_curve_config_path,
        conventions_path,
        market_data_path,
        market_data_path.parent,
        asof,
        case_id,
        curve_config_path,
    )
    hashes = tuple(sorted(source_hashes.items()))
    columns: list[CurveBuildingColumn] = []
    for role, name, reference in selected:
        curve = candidates.get(reference)
        if role not in {"discount", "yield", "index"}:
            blocker = f"no verified {role} report-series builder is available"
            columns.append(CurveBuildingColumn(role, name, reference, None, (), blocker))
            continue
        if curve is None:
            blocker = candidate_blockers.get(
                reference, "no verified Python builder produced the selected source"
            )
            columns.append(CurveBuildingColumn(role, name, reference, None, (), blocker))
            continue
        values = _sample_curve(curve, asof, grid)
        columns.append(CurveBuildingColumn(role, name, reference, values, hashes))
    calibration_blocker = (
        "requested today's-market calibration companion is unavailable for these raw "
        "CurveBuilding inputs"
        if request.output_todays_market_calibration
        else ""
    )
    return CurveBuildingCurvesCoverage(
        case_id,
        asof,
        request,
        selected_market.selected_configuration,
        grid,
        tuple(columns),
        hashes,
        calibration_blocker,
    )


__all__ = [
    "ORE_SOURCE_COMMIT",
    "CURVEBUILDING_CASES",
    "CurveBuildingColumn",
    "CurveBuildingCurvesCoverage",
    "inspect_curvebuilding_curves_report",
]
