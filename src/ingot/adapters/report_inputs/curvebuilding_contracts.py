"""Public CurveBuilding report contracts and source identity constants."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.reports.curves import CurveReportColumn, CurveReportValues
from ingot.ore_definitions.curves import CurvesRequest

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
    helper_quote_residuals: tuple[tuple[str, int, float], ...] = ()

    def __post_init__(self) -> None:
        grid = tuple(self.grid)
        columns = tuple(self.columns)
        hashes = tuple(self.source_hashes)
        residuals = tuple((reference, int(count), float(maximum))
                          for reference, count, maximum in self.helper_quote_residuals)
        if (
            not isinstance(self.case_id, str) or not self.case_id.strip()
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
            or len({reference for reference, _, _ in residuals}) != len(residuals)
            or any(
                not reference or count < 1 or not isfinite(maximum) or maximum < 0
                or not any(column.reference == reference and column.computed for column in columns)
                for reference, count, maximum in residuals
            )
        ):
            raise ValueError("CurveBuilding curves coverage manifest is incomplete")
        if not self.request.output_todays_market_calibration and self.market_calibration_blocker:
            raise ValueError("unrequested market calibration companion cannot have a blocker")
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "source_hashes", hashes)
        object.__setattr__(self, "helper_quote_residuals", residuals)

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

    @property
    def report_values(self) -> CurveReportValues:
        """Return generic values for the report renderer, without source metadata."""
        return CurveReportValues(self.grid, tuple(
            CurveReportColumn(column.name, column.values, column.blocker)
            for column in self.columns))
