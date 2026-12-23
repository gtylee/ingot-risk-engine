"""Typed ORE CrossAssetModelData resolution for explicitly ordered factors.

Resolution follows the pinned ORE CrossAssetModelData contract: currencies
retain XML order, the first IR parametrization is domestic, FX parametrizations
follow foreign-currency order, and a complete ``default`` model is copied only
when a currency-specific model is absent.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ingot.ore_definitions._sobol_options import sobol_options
from ingot.ore_definitions._xml_common import parse_period
from ingot.ore_definitions.types import GridInput, PeriodSpec


def _fields(node: ET.Element) -> tuple[tuple[str, str], ...]:
    values: list[tuple[str, str]] = []

    def visit(parent: ET.Element, prefix: tuple[str, ...]) -> None:
        for child in parent:
            path = (*prefix, child.tag)
            if len(child):
                visit(child, path)
            else:
                values.append(("/".join(path), (child.text or "").strip()))

    visit(node, ())
    return tuple(values)


@dataclass(frozen=True, slots=True)
class OreComponentConfiguration:
    """Immutable leaf values of one ORE LGM component configuration."""

    currency: str
    qualifier: str
    fields: tuple[tuple[str, str], ...]
    cloned_from: str | None = None

    def value(self, path: str, *, default: str | None = None) -> str:
        matches = [value for key, value in self.fields if key == path]
        if len(matches) > 1:
            raise ValueError(f"duplicate ORE LGM field {path}")
        if not matches:
            if default is not None:
                return default
            raise ValueError(f"missing ORE LGM field {path}")
        return matches[0]


@dataclass(frozen=True, slots=True)
class OreFxConfiguration:
    """Immutable leaf values for one ORE CrossCcyLGM component."""

    foreign_currency: str
    domestic_currency: str
    qualifier: str
    fields: tuple[tuple[str, str], ...]
    cloned_from: str | None = None

    def value(self, path: str, *, default: str | None = None) -> str:
        matches = [value for key, value in self.fields if key == path]
        if len(matches) > 1:
            raise ValueError(f"duplicate ORE FX field {path}")
        if not matches:
            if default is not None:
                return default
            raise ValueError(f"missing ORE FX field {path}")
        return matches[0]


@dataclass(frozen=True, slots=True)
class OreProcessConfiguration:
    """Explicit process clock, date-grid and random-stream settings."""

    scenario: str
    calendar: tuple[str, ...]
    grid: str
    sequence: str
    seed: int
    samples: int
    discretization: str
    ordering: str
    direction_integers: str
    day_counter: str
    grid_input: GridInput
    resolved_calendar_name: str | None = None

    def __post_init__(self) -> None:
        if (not self.scenario or not self.calendar
                or any(not value or value != value.strip() for value in self.calendar)
                or len(self.calendar) != len(set(self.calendar))
                or not self.grid or self.grid_input.source != self.grid
                or not self.sequence or isinstance(self.seed, bool) or self.seed < 0
                or isinstance(self.samples, bool) or self.samples <= 0
                or not self.discretization or not self.ordering
                or not self.direction_integers or not self.day_counter.strip()
                or (self.resolved_calendar_name is not None
                    and not self.resolved_calendar_name.strip())):
            raise ValueError("invalid explicit ORE process configuration")


@dataclass(frozen=True, slots=True)
class OreCrossAssetConfiguration:
    """Resolved IR/FX model inputs with ORE's ordered currency and factor axes."""

    domestic_currency: str
    currencies: tuple[str, ...]
    rate_models: tuple[OreComponentConfiguration, ...]
    fx_models: tuple[OreFxConfiguration, ...]
    factor_order: tuple[str, ...]
    correlation: tuple[tuple[float, ...], ...]
    measure: str
    discretization: str
    salvaging_algorithm: str
    bootstrap_tolerance: float
    process: OreProcessConfiguration
    source_sha256: str
    explicit_correlation_pairs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        rates = tuple(model.currency for model in self.rate_models)
        fx_pairs = tuple((model.foreign_currency, model.domestic_currency) for model in self.fx_models)
        expected_pairs = tuple((currency, self.domestic_currency) for currency in self.currencies[1:])
        matrix = np.asarray(self.correlation, dtype=float)
        if (not self.currencies or self.currencies[0] != self.domestic_currency
                or len(self.currencies) != len(set(self.currencies))
                or rates != self.currencies or fx_pairs != expected_pairs
                or self.factor_order != (tuple(f"IR:{currency}" for currency in self.currencies)
                                         + tuple(f"FX:{foreign}{domestic}"
                                                 for foreign, domestic in fx_pairs))
                or matrix.shape != (len(self.factor_order), len(self.factor_order))
                or not np.isfinite(matrix).all()
                or not np.allclose(matrix, matrix.T, atol=1e-13, rtol=0)
                or not np.allclose(np.diag(matrix), 1.0, atol=1e-13, rtol=0)
                or len({frozenset(pair) for pair in self.explicit_correlation_pairs})
                   != len(self.explicit_correlation_pairs)
                or any(len(pair) != 2 or pair[0] == pair[1]
                       or not set(pair).issubset(self.factor_order)
                       for pair in self.explicit_correlation_pairs)
                or np.linalg.eigvalsh(matrix)[0] < -1e-12
                or self.measure not in {"LGM", "BA"}
                or self.discretization != "Exact"
                or self.salvaging_algorithm != "None"
                or not isfinite(self.bootstrap_tolerance) or self.bootstrap_tolerance <= 0
                or len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)):
            raise ValueError("invalid ordered ORE cross-asset model configuration")


@dataclass(frozen=True, slots=True)
class OreSimulationModelInput:
    cross_asset: OreCrossAssetConfiguration
    process: OreProcessConfiguration
    source_sha256: str

    def __post_init__(self) -> None:
        if (self.cross_asset.process != self.process
                or self.cross_asset.source_sha256 != self.source_sha256
                or len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)):
            raise ValueError("ORE simulation model input has inconsistent process or source identity")


def _required_text(node: ET.Element, path: str) -> str:
    found = node.findall(path)
    if len(found) != 1:
        raise ValueError(f"ORE model input requires exactly one {path}")
    value = (found[0].text or "").strip()
    if not value:
        raise ValueError(f"ORE model input requires nonempty {path}")
    return value


def _csv(value: str, path: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in value.split(","))
    if not values or any(not part for part in values):
        raise ValueError(f"invalid ORE list in {path}")
    return values


def _process(root: ET.Element) -> OreProcessConfiguration:
    parameters = root.find("./Parameters")
    if parameters is None:
        raise ValueError("ORE Simulation Parameters section is required")
    calendar = _csv(_required_text(parameters, "./Calendar"), "Parameters/Calendar")
    pieces = _csv(_required_text(parameters, "./Grid"), "Parameters/Grid")
    grid = ",".join(pieces)
    if len(pieces) <= 2 and pieces[0].isdigit():
        count = int(pieces[0])
        if count <= 0:
            raise ValueError("ORE uniform grid count must be positive")
        spacing = (parse_period(pieces[1]) if len(pieces) == 2
                   else PeriodSpec(1, "Y", "1Y"))
        grid_input = GridInput(grid, "uniform", count=count, spacing=spacing)
    else:
        grid_input = GridInput(grid, "explicit", periods=tuple(
            parse_period(piece, allow_zero=True) for piece in pieces))
    scenario = ("Simple" if parameters.find("./Scenario") is None
                else _required_text(parameters, "./Scenario"))
    sequence = _required_text(parameters, "./Sequence")
    day_counter = (parameters.findtext("./DayCounter") or "").strip() or "Actual/Actual (ISDA)"
    try:
        seed = int(_required_text(parameters, "./Seed"))
        samples = int(_required_text(parameters, "./Samples"))
    except ValueError as exc:
        raise ValueError("ORE process seed and sample count must be integers") from exc
    discretization = (parameters.findtext("./Discretization") or "").strip() or "Exact"
    ordering, directions = sobol_options(parameters)
    if seed < 0 or samples <= 0:
        raise ValueError("ORE process seed and sample count must be non-negative and positive")
    return OreProcessConfiguration(scenario, calendar, grid, sequence, seed, samples,
                                   discretization, ordering, directions, day_counter,
                                   grid_input)


def _cross_asset(root: ET.Element, digest: str, process: OreProcessConfiguration) -> OreCrossAssetConfiguration:
    model = root if root.tag == "CrossAssetModel" else root.find("./CrossAssetModel")
    if model is None:
        raise ValueError("ORE CrossAssetModel section is required")
    domestic = _required_text(model, "./DomesticCcy").upper()
    currency_nodes = model.findall("./Currencies/Currency")
    currencies = tuple((node.text or "").strip().upper() for node in currency_nodes)
    if not currencies or any(not value for value in currencies):
        raise ValueError("ORE CrossAssetModel requires an ordered Currencies list")
    if currencies[0] != domestic:
        raise ValueError("ORE domestic currency must be the first ordered IR currency")
    if any(len(currency) != 3 or not currency.isalpha() for currency in currencies):
        raise ValueError("ORE cross-asset currencies must be explicit three-letter codes")

    ir_parent = model.find("./InterestRateModels")
    ir_nodes = [] if ir_parent is None else ir_parent.findall("./LGM")
    ir_by_currency: dict[str, OreComponentConfiguration] = {}
    for node in ir_nodes:
        qualifier = (node.get("ccy") or "").strip().upper()
        if not qualifier:
            raise ValueError("ORE LGM configuration requires an explicit ccy qualifier")
        if qualifier in ir_by_currency:
            raise ValueError(f"duplicate ORE LGM configuration for {qualifier}")
        ir_by_currency[qualifier] = OreComponentConfiguration(qualifier, qualifier, _fields(node))
    resolved_rates: list[OreComponentConfiguration] = []
    for currency in currencies:
        selected = ir_by_currency.get(currency)
        if selected is not None:
            resolved_rates.append(selected)
            continue
        default = ir_by_currency.get("DEFAULT")
        if default is None:
            raise ValueError(f"ORE LGM configuration is missing for {currency} and default")
        resolved_rates.append(OreComponentConfiguration(
            currency, "DEFAULT", default.fields, "DEFAULT"))

    fx_parent = model.find("./ForeignExchangeModels")
    fx_nodes = [] if fx_parent is None else fx_parent.findall("./CrossCcyLGM")
    fx_by_currency: dict[str, OreFxConfiguration] = {}
    for node in fx_nodes:
        qualifier = (node.get("foreignCcy") or "").strip().upper()
        if not qualifier:
            raise ValueError("ORE CrossCcyLGM requires an explicit foreignCcy qualifier")
        if qualifier in fx_by_currency:
            raise ValueError(f"duplicate ORE CrossCcyLGM configuration for {qualifier}")
        domestic_config = _required_text(node, "./DomesticCcy").upper()
        fx_by_currency[qualifier] = OreFxConfiguration(
            qualifier, domestic_config, qualifier, _fields(node))
    resolved_fx: list[OreFxConfiguration] = []
    for foreign in currencies[1:]:
        selected = fx_by_currency.get(foreign)
        if selected is None:
            default = fx_by_currency.get("DEFAULT")
            if default is None:
                raise ValueError(f"ORE FX configuration is missing for {foreign} and default")
            selected = OreFxConfiguration(foreign, default.domestic_currency,
                "DEFAULT", default.fields, "DEFAULT")
        if selected.domestic_currency != domestic:
            raise ValueError(f"ORE FX configuration for {foreign} targets another domestic currency")
        resolved_fx.append(selected)

    factor_order = (tuple(f"IR:{currency}" for currency in currencies)
                    + tuple(f"FX:{model.foreign_currency}{domestic}" for model in resolved_fx))
    factors = set(factor_order)
    matrix = np.eye(len(factor_order), dtype=float)
    index = {factor: i for i, factor in enumerate(factor_order)}
    corr_parent = model.find("./InstantaneousCorrelations")
    seen: set[frozenset[str]] = set()
    explicit_pairs: list[tuple[str, str]] = []
    if corr_parent is not None:
        for node in corr_parent.findall("./Correlation"):
            first, second = node.get("factor1"), node.get("factor2")
            if first not in factors or second not in factors or first == second:
                raise ValueError("ORE correlation references an unknown or repeated factor")
            pair = frozenset((first, second))
            if pair in seen:
                raise ValueError("duplicate ORE instantaneous correlation")
            seen.add(pair)
            explicit_pairs.append((first, second))
            try:
                value = float((node.text or "").strip())
            except ValueError as exc:
                raise ValueError("ORE instantaneous correlation must be numeric") from exc
            if not isfinite(value) or abs(value) > 1:
                raise ValueError("ORE instantaneous correlation must lie in [-1,1]")
            i, j = index[first], index[second]
            matrix[i, j] = matrix[j, i] = value

    try:
        tolerance = float(_required_text(model, "./BootstrapTolerance"))
    except ValueError as exc:
        raise ValueError("ORE bootstrap tolerance must be numeric") from exc
    measure = (model.findtext("./Measure") or "").strip() or "LGM"
    discretization = (model.findtext("./Discretization") or "").strip() or "Exact"
    salvaging = (model.findtext("./SalvagingAlgorithm") or "").strip() or "None"
    return OreCrossAssetConfiguration(domestic, currencies, tuple(resolved_rates),
        tuple(resolved_fx), factor_order, tuple(map(tuple, matrix)), measure,
        discretization, salvaging, tolerance, process, digest, tuple(explicit_pairs))


def parse_ore_simulation_model(xml: bytes | str) -> OreSimulationModelInput:
    """Parse ORE model and process inputs without applying a source pin."""
    raw = xml.encode("utf-8") if isinstance(xml, str) else bytes(xml)
    digest = sha256(raw).hexdigest()
    root = ET.fromstring(raw)
    process = _process(root)
    cross_asset = _cross_asset(root, digest, process)
    return OreSimulationModelInput(cross_asset, process, digest)


__all__ = [
    "OreComponentConfiguration",
    "OreCrossAssetConfiguration", "OreFxConfiguration",
    "OreProcessConfiguration", "OreSimulationModelInput",
    "parse_ore_simulation_model",
]
