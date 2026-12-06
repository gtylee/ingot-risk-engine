"""Raw-config adapter for secondary zero-spread and SIFMA ratio curves."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    ORE_SOURCE_COMMIT,
    CurveBuildingRawError,
)
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.zero_spread_curve import ZeroSpreadPoint, build_zero_spread_curve


@dataclass(frozen=True, slots=True)
class CurveBuildingSecondarySources:
    curve_config: Path
    conventions: Path
    market_data: Path
    fixings: Path | None = None
    asof: date = date(2016, 2, 5)


@dataclass(frozen=True, slots=True)
class CurveBuildingSecondaryDependency:
    curve_id: str
    dates: tuple[date, ...]
    discounts: tuple[float, ...]

    def __post_init__(self) -> None:
        nodes = DiscountCurveNodes(tuple(self.dates), tuple(self.discounts))
        if not self.curve_id:
            raise ValueError("secondary curve dependency needs a configured curve ID")
        object.__setattr__(self, "dates", nodes.dates)
        object.__setattr__(self, "discounts", nodes.discounts)

    @classmethod
    def from_curve(
        cls, curve_id: str, curve: ql.YieldTermStructure
    ) -> "CurveBuildingSecondaryDependency":
        if not isinstance(curve, ql.YieldTermStructure):
            raise ValueError("curve dependency must be a QuantLib yield term structure")
        return cls(
            curve_id,
            tuple(date(d.year(), d.month(), d.dayOfMonth()) for d in curve.dates()),
            tuple(float(value) for value in curve.discounts()),
        )


@dataclass(frozen=True, slots=True)
class SecondarySpreadQuote:
    curve_id: str
    quote_key: str
    spread: float
    maturity: date


@dataclass(frozen=True, slots=True)
class SecondaryBmaPillar:
    curve_id: str
    quote_key: str
    quote: float
    maturity: date
    implied_quote: float
    residual: float


@dataclass(frozen=True, slots=True)
class ZeroSpreadCurveSpec:
    curve_id: str
    reference_curve_id: str
    compounding: int
    frequency: int
    quotes: tuple[SecondarySpreadQuote, ...]


@dataclass(frozen=True, slots=True)
class CurveBuildingSecondaryClosure:
    asof: date
    ore_source_commit: str
    curve_ids: tuple[str, ...]
    dependencies: tuple[CurveBuildingSecondaryDependency, ...]
    zero_spread_specs: tuple[ZeroSpreadCurveSpec, ...]
    bootstrapped_curve_nodes: tuple[tuple[str, tuple[tuple[date, float], ...]], ...]
    zero_spread_quotes: tuple[SecondarySpreadQuote, ...]
    bma_pillars: tuple[SecondaryBmaPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if (
            not self.curve_ids
            or len(set(self.curve_ids)) != len(self.curve_ids)
            or any(not curve_id for curve_id in self.curve_ids)
            or len(self.ore_source_commit) != 40
            or not self.source_sha256
            or len({name for name, _ in self.source_sha256}) != len(self.source_sha256)
        ):
            raise ValueError("secondary curve closure is incomplete")
        object.__setattr__(self, "curve_ids", tuple(self.curve_ids))
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        object.__setattr__(self, "zero_spread_specs", tuple(self.zero_spread_specs))
        object.__setattr__(self, "bootstrapped_curve_nodes", tuple(self.bootstrapped_curve_nodes))
        object.__setattr__(self, "zero_spread_quotes", tuple(self.zero_spread_quotes))
        object.__setattr__(self, "bma_pillars", tuple(self.bma_pillars))
        object.__setattr__(self, "source_sha256", tuple(self.source_sha256))

    @property
    def curves(self) -> Mapping[str, ql.YieldTermStructure]:
        built: dict[str, ql.YieldTermStructure] = {
            dep.curve_id: DiscountCurveNodes(dep.dates, dep.discounts).to_quantlib(
                ql.Actual365Fixed()
            )
            for dep in self.dependencies
        }
        outputs: dict[str, ql.YieldTermStructure] = {}
        remaining_specs = list(self.zero_spread_specs)
        remaining_nodes = dict(self.bootstrapped_curve_nodes)
        while remaining_specs or remaining_nodes:
            progressed = False
            for spec in tuple(remaining_specs):
                reference = built.get(spec.reference_curve_id)
                if reference is None:
                    continue
                points = tuple(
                    ZeroSpreadPoint(row.maturity, row.spread)
                    for row in spec.quotes
                )
                curve = build_zero_spread_curve(
                    reference,
                    points,
                    compounding=spec.compounding,
                    frequency=spec.frequency,
                )
                built[spec.curve_id] = curve
                outputs[spec.curve_id] = curve
                remaining_specs.remove(spec)
                progressed = True
            for curve_id, nodes in tuple(remaining_nodes.items()):
                curve = DiscountCurveNodes(
                    tuple(day for day, _ in nodes),
                    tuple(value for _, value in nodes),
                ).to_quantlib(ql.Actual365Fixed())
                built[curve_id] = curve
                outputs[curve_id] = curve
                del remaining_nodes[curve_id]
                progressed = True
            if not progressed:
                raise ValueError("secondary curve closure has an unresolved reference curve")
        if set(outputs) != set(self.curve_ids):
            raise ValueError("secondary curve closure does not match its requested curve IDs")
        return MappingProxyType(outputs)


def build_curvebuilding_secondary_curves(
    sources: CurveBuildingSecondarySources,
    curve_ids: tuple[str, ...],
    dependencies: Mapping[str, ql.YieldTermStructure],
) -> CurveBuildingSecondaryClosure:
    """Build configured ZeroSpread and SIFMA BMA curves from raw ORE inputs.

    Curve IDs, dependency IDs, quote IDs and conventions are resolved from the
    supplied XML. Dependency curves are copied to dated discount nodes before
    entering an isolated QuantLib worker.
    """
    selected = tuple(curve_ids)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(not isinstance(curve_id, str) or not curve_id for curve_id in selected)
        or not dependencies
    ):
        raise CurveBuildingRawError("selected curve IDs and explicit dependency curves are required")
    dependency_nodes = []
    for curve_id, curve in dependencies.items():
        node_set = CurveBuildingSecondaryDependency.from_curve(curve_id, curve)
        if node_set.dates[0] != sources.asof:
            raise CurveBuildingRawError(f"dependency {curve_id} does not match the configured as-of date")
        dependency_nodes.append(node_set)

    source_paths = {
        "curve_config": sources.curve_config,
        "conventions": sources.conventions,
        "market_data": sources.market_data,
    }
    if sources.fixings is not None:
        source_paths["fixings"] = sources.fixings
    for label, path in source_paths.items():
        if path.is_symlink() or not path.is_file():
            raise CurveBuildingRawError(f"{label} must be a regular raw source file")

    request = json.dumps(
        {
            "curve_config": str(sources.curve_config.resolve()),
            "conventions": str(sources.conventions.resolve()),
            "market_data": str(sources.market_data.resolve()),
            "fixings": str(sources.fixings.resolve()) if sources.fixings else None,
            "asof": sources.asof.isoformat(),
            "curve_ids": selected,
            "dependencies": [
                {
                    "curve_id": item.curve_id,
                    "dates": [day.isoformat() for day in item.dates],
                    "discounts": item.discounts,
                }
                for item in dependency_nodes
            ],
        }
    )
    completed = subprocess.run(
        [sys.executable, "-m", "ingot.adapters.market_inputs.curvebuilding_raw_secondary_worker"],
        input=request,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if completed.returncode:
        raise CurveBuildingRawError(completed.stderr.strip() or "secondary curve worker failed")
    try:
        data = json.loads(completed.stdout)
        dependencies_out = tuple(
            CurveBuildingSecondaryDependency(
                item["curve_id"],
                tuple(date.fromisoformat(value) for value in item["dates"]),
                tuple(item["discounts"]),
            )
            for item in data["dependencies"]
        )
        specs = tuple(
            ZeroSpreadCurveSpec(
                item["curve_id"],
                item["reference_curve_id"],
                int(item["compounding"]),
                int(item["frequency"]),
                tuple(
                    SecondarySpreadQuote(
                        item["curve_id"],
                        row["quote_key"],
                        float(row["spread"]),
                        date.fromisoformat(row["maturity"]),
                    )
                    for row in item["quotes"]
                ),
            )
            for item in data["zero_spread_specs"]
        )
        curve_nodes = tuple(
            (
                item["curve_id"],
                tuple((date.fromisoformat(day), float(value)) for day, value in item["nodes"]),
            )
            for item in data["bootstrapped_curve_nodes"]
        )
        zero_quotes = tuple(
            SecondarySpreadQuote(
                item["curve_id"],
                item["quote_key"],
                float(item["spread"]),
                date.fromisoformat(item["maturity"]),
            )
            for item in data["zero_spread_quotes"]
        )
        bma_pillars = tuple(
            SecondaryBmaPillar(
                item["curve_id"],
                item["quote_key"],
                float(item["quote"]),
                date.fromisoformat(item["maturity"]),
                float(item["implied_quote"]),
                float(item["residual"]),
            )
            for item in data["bma_pillars"]
        )
        return CurveBuildingSecondaryClosure(
            date.fromisoformat(data["asof"]),
            ORE_SOURCE_COMMIT,
            tuple(data["curve_ids"]),
            dependencies_out,
            specs,
            curve_nodes,
            zero_quotes,
            bma_pillars,
            tuple(tuple(item) for item in data["source_sha256"]),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CurveBuildingRawError("secondary curve worker returned an invalid closure") from exc


__all__ = [
    "CurveBuildingSecondarySources",
    "CurveBuildingSecondaryDependency",
    "CurveBuildingSecondaryClosure",
    "SecondarySpreadQuote",
    "SecondaryBmaPillar",
    "build_curvebuilding_secondary_curves",
]
